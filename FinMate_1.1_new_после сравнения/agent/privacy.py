import copy
import re
from typing import Any
from urllib.parse import urlparse

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})

_IBAN_RE = re.compile(r"\bBY\d{2}[A-Z0-9]{16,28}\b")
_UNP_RE = re.compile(r"\b\d{9}\b")
_MONEY_TEXT_RE = re.compile(r"(?<!\d)(\d[\d\s]{0,12}(?:[.,]\d{1,2})?)\s*(?:BYN|руб(?:\.|лей|ля|ль)?)\b", re.IGNORECASE)

_MONEY_KEYS = frozenset(
    {
        "balance",
        "amount",
        "total_balance_byn",
        "total_favorite_payments_byn",
        "total_all_payments_byn",
        "projected_after_favorites_byn",
        "projected_after_all_byn",
        "deficit_for_favorites_byn",
        "deficit_for_all_byn",
        "available_balance",
        "shortfall",
        "new_balance",
    }
)
_IBAN_KEYS = frozenset(
    {
        "account",
        "from_account",
        "from_account_id",
        "customer_account",
        "counterparty_account",
        "recipient_account",
        "recipient_iban",
        "iban",
    }
)
_UNP_KEYS = frozenset({"unp", "counterparty_unp", "recipient_unp"})
_PERSON_KEYS = frozenset({"chiefName", "chief_name"})


def validate_loopback_base_url(base_url: str) -> str:
    """Блокирует отправку данных во внешние LLM-сервисы (п. 5.1.2 ТЗ)."""
    parsed = urlparse(base_url.strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Запрещено отправлять банковские данные во внешний LLM-сервис ({base_url}). "
            f"Разрешены только локальные адреса (localhost / 127.0.0.1 / ::1)."
        )
    return base_url.strip()


class PIIMasker:
    """Маскирует балансы, суммы, IBAN, УНП и ФИО перед отправкой в LLM и восстанавливает их в ответе."""

    def __init__(self) -> None:
        self._value_to_token: dict[str, str] = {}
        self._token_to_value: dict[str, str] = {}
        self._counters: dict[str, int] = {"SUM": 0, "IBAN": 0, "UNP": 0, "PERSON": 0}

    def _register(self, category: str, raw_value: str) -> str:
        val = str(raw_value).strip()
        if not val:
            return val
        if val in self._value_to_token:
            return self._value_to_token[val]
        self._counters[category] = self._counters.get(category, 0) + 1
        token = f"[{category}_{self._counters[category]}]"
        self._value_to_token[val] = token
        self._token_to_value[token] = val
        return token

    def mask_json(self, data: Any) -> Any:
        """Возвращает копию JSON-структуры, где все суммы, балансы, IBAN, УНП и ФИО заменены на токены."""
        return self._mask_node(copy.deepcopy(data))

    def _mask_node(self, node: Any, parent_key: str = "") -> Any:
        if isinstance(node, dict):
            masked: dict[str, Any] = {}
            for k, v in node.items():
                if v is None:
                    masked[k] = None
                elif k in _MONEY_KEYS and isinstance(v, (int, float)):
                    formatted = f"{float(v):.2f}"
                    masked[k] = self._register("SUM", formatted)
                elif k in _IBAN_KEYS and isinstance(v, str) and v.strip():
                    masked[k] = self._register("IBAN", v.strip())
                elif k == "accounts" and isinstance(v, list) and all(isinstance(x, str) for x in v):
                    masked[k] = [self._register("IBAN", x) for x in v]
                elif k in _UNP_KEYS and isinstance(v, str) and v.strip():
                    masked[k] = self._register("UNP", v.strip())
                elif k in _PERSON_KEYS and isinstance(v, str) and v.strip():
                    masked[k] = self._register("PERSON", v.strip())
                elif isinstance(v, (dict, list)):
                    masked[k] = self._mask_node(v, parent_key=k)
                elif isinstance(v, str):
                    masked[k] = self.mask_text(v)
                else:
                    masked[k] = v
            return masked
        if isinstance(node, list):
            return [self._mask_node(item, parent_key=parent_key) for item in node]
        if isinstance(node, str):
            return self.mask_text(node)
        return node

    def mask_text(self, text: str) -> str:
        """Маскирует IBAN, УНП и суммы в тексте (например, в истории диалога перед отправкой в LLM)."""
        if not text:
            return text
        out = _IBAN_RE.sub(lambda m: self._register("IBAN", m.group(0)), text)
        out = _MONEY_TEXT_RE.sub(lambda m: f"{self._register('SUM', m.group(1).replace(' ', ''))} BYN", out)
        out = _UNP_RE.sub(lambda m: self._register("UNP", m.group(0)), out)
        return out

    def unmask_text(self, text: str) -> str:
        """Подставляет реальные значения обратно вместо токенов [SUM_1] (и даже если LLM опустила скобки: SUM_1)."""
        if not text:
            return text
        out = text
        for token, real_val in self._token_to_value.items():
            out = out.replace(token, real_val)
            bare = token.strip("[]")
            if bare and bare in out:
                out = re.sub(rf"\b{re.escape(bare)}\b", real_val, out)
        return out

    def get_masked_tokens_preview(self) -> dict[str, str]:
        """Сводка токенов для панели «Рентген» (чтобы жюри видело факт сокрытия данных от LLM)."""
        preview: dict[str, str] = {}
        for token in self._token_to_value:
            if token.startswith("[SUM_"):
                preview[token] = "скрыто от LLM (сумма/баланс)"
            elif token.startswith("[IBAN_"):
                preview[token] = "скрыто от LLM (счёт IBAN)"
            elif token.startswith("[UNP_"):
                preview[token] = "скрыто от LLM (УНП)"
            elif token.startswith("[PERSON_"):
                preview[token] = "скрыто от LLM (ФИО)"
            else:
                preview[token] = "скрыто от LLM"
        return preview
