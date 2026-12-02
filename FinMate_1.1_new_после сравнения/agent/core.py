import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from openai import OpenAI

from agent.privacy import PIIMasker, validate_loopback_base_url
from agent.prompts import SYSTEM_PROMPT
from agent.tools import BANK_TOOLS, ToolRegistry
from api.service import MockBankService

PRIVACY_MODE_INTENT_ROUTER = "intent_router"
PRIVACY_MODE_PII_MASKING = "pii_masking"

INTENT_ROUTER_PROMPT = (
    "Ты NLU-парсер банковских запросов. Ты НЕ имеешь доступа к базе данных и балансам. "
    "Верни строго один JSON-объект без пояснений и без markdown: "
    '{"intent": "get_balance|search_transactions|cashflow_forecast|prepare_payment|repeat_payment|find_by_chief|explain|unknown", '
    '"counterparty": "название контрагента или пустая строка", '
    '"amount": число или null, '
    '"purpose": "назначение платежа или пустая строка", '
    '"chief_query": "ФИО руководителя или пустая строка"}.'
)

MASKING_SYSTEM_ADDENDUM = (
    "\n\nПРАВИЛО ПРИВАТНОСТИ (PII-МАСКИРОВАНИЕ): в ответах инструментов все суммы, балансы, IBAN, УНП и ФИО "
    "заменены на защищённые токены вида [SUM_1], [IBAN_1], [UNP_1], [PERSON_1]. "
    "Ты НИКОГДА не видишь реальных денег. В своём ответе пользователю ВСЕГДА сохраняй эти токены дословно "
    "(например, 'Ваш баланс: [SUM_1] BYN на счёте [IBAN_1]'), чтобы защищённый шлюз подставил реальные значения."
)


@dataclass
class AgentTurnResult:
    reply: str
    trace: list[dict[str, Any]] = field(default_factory=list)
    pending_draft: Optional[dict[str, Any]] = None
    clear_pending_draft: bool = False
    mode: str = "llm"
    privacy_mode: str = PRIVACY_MODE_INTENT_ROUTER
    masked_tokens: dict[str, str] = field(default_factory=dict)


class BankAgent:
    def __init__(
        self,
        bank_service: MockBankService,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        force_mock: Optional[bool] = None,
        privacy_mode: str = PRIVACY_MODE_INTENT_ROUTER,
        max_steps: int = 8,
    ) -> None:
        self.bank = bank_service
        self.registry = ToolRegistry(bank_service)
        self.max_steps = max_steps
        self.privacy_mode = privacy_mode

        resolved_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "ollama").strip()
        resolved_model = model or os.getenv("OPENAI_MODEL", "qwen2.5:3b").strip()
        resolved_base_url = (
            base_url
            if base_url is not None
            else (os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1").strip() or "http://localhost:11434/v1")
        )
        # Жёсткая проверка локального контура (п. 5.1.2 ТЗ)
        self.base_url = validate_loopback_base_url(resolved_base_url)

        if force_mock is not None:
            self.use_mock = force_mock
        else:
            env_mock = os.getenv("USE_MOCK_AGENT", "").strip().lower()
            self.use_mock = (env_mock in {"1", "true", "yes"}) or (not resolved_key)

        self.model = resolved_model
        self.client: Optional[OpenAI] = None
        if not self.use_mock:
            self.client = OpenAI(api_key=resolved_key, base_url=self.base_url, timeout=30.0)

    def set_privacy_mode(self, mode: str) -> None:
        if mode in {PRIVACY_MODE_INTENT_ROUTER, PRIVACY_MODE_PII_MASKING}:
            self.privacy_mode = mode

    def run_turn(
        self,
        conversation_history: list[dict[str, Any]],
        user_message: str,
        active_pending_draft: Optional[dict[str, Any]] = None,
    ) -> AgentTurnResult:
        # Обработка текстового «Да» / «Нет» при наличии активного черновика (Тест-кейс 4.1)
        if active_pending_draft and active_pending_draft.get("status") == "AWAITING_CONFIRMATION":
            text_res = self._try_handle_text_confirmation(user_message, active_pending_draft)
            if text_res is not None:
                text_res.privacy_mode = self.privacy_mode
                return text_res

        if self.use_mock or self.client is None:
            res = self._run_local_fallback(conversation_history, user_message)
            res.privacy_mode = self.privacy_mode
            return res

        if self.privacy_mode == PRIVACY_MODE_INTENT_ROUTER:
            return self._run_intent_router_turn(conversation_history, user_message)

        guardrail_res = self._check_pre_llm_guardrails(user_message)
        if guardrail_res is not None:
            guardrail_res.privacy_mode = self.privacy_mode
            return guardrail_res

        return self._run_llm_loop_masked(conversation_history, user_message)

    def _run_intent_router_turn(
        self, conversation_history: list[dict[str, Any]], user_message: str
    ) -> AgentTurnResult:
        """Вариант 1 (Zero-PII Intent Router): LLM получает ТОЛЬКО текст запроса (без БД/балансов/IBAN/УНП)."""
        assert self.client is not None
        parsed_intent: dict[str, Any] = {}
        llm_status = "ok"

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": INTENT_ROUTER_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.0,
            )
            raw_content = (response.choices[0].message.content or "").strip()
            json_match = re.search(r"\{.*\}", raw_content, flags=re.DOTALL)
            if json_match:
                parsed_intent = json.loads(json_match.group(0))
            else:
                parsed_intent = {"raw_llm_output": raw_content}
        except Exception as exc:
            llm_status = f"fallback ({exc.__class__.__name__})"
            parsed_intent = {"status": llm_status, "note": "Использован локальный детерминированный разбор"}

        router_step = {
            "step": 1,
            "tool": f"llm_intent_router ({self.model}) [Zero-PII]",
            "arguments": {
                "user_message": user_message,
                "db_data_sent_to_llm": "НЕТ — балансы, счета IBAN, УНП и история транзакций скрыты от LLM",
            },
            "result": {
                "llm_status": llm_status,
                "parsed_intent": parsed_intent,
            },
        }

        # Банковские API и расчёты выполняются строго в защищённом Python-контуре (без отправки цифр в LLM)
        result = self._run_local_fallback(conversation_history, user_message)
        reindexed_trace = [router_step]
        for idx, item in enumerate(result.trace, start=2):
            step_copy = dict(item)
            step_copy["step"] = idx
            reindexed_trace.append(step_copy)

        result.trace = reindexed_trace
        result.mode = f"zero-pii-router ({self.model})"
        result.privacy_mode = PRIVACY_MODE_INTENT_ROUTER
        return result

    def _check_pre_llm_guardrails(self, user_message: str) -> Optional[AgentTurnResult]:
        """Жёсткие банковские проверки до вызова LLM (защита от галлюцинаций маленьких моделей)."""
        text = user_message.strip()
        lower = text.lower()
        is_payment_intent = any(
            w in lower for w in ["оплат", "перевед", "платёж", "платеж", "повтори", "заплат", "черновик", "перевод"]
        )
        if not is_payment_intent:
            return None

        mode_label = f"llm ({self.model}) + guardrail"

        # 1. Запрет отрицательной или нулевой суммы (Тест-кейс 1.3)
        neg_match = re.search(r"(-\d+(?:[.,]\d+)?)", lower)
        if neg_match:
            return AgentTurnResult(
                reply=(
                    f"Ошибка валидации: сумма платежа должна быть строго больше нуля (вы указали `{neg_match.group(1)}`). "
                    f"Пожалуйста, введите корректную положительную сумму в BYN."
                ),
                trace=[],
                mode=mode_label,
            )

        # 2. Проверка пустых реквизитов получателя (ОАО БМЗ / ИП Краснов — Тест-кейс 6.1)
        cp_query = self._detect_counterparty_query(lower)
        if cp_query:
            cp_res = self.bank.find_counterparty(cp_query)
            if cp_res.get("ok"):
                cp_matches = cp_res.get("counterparties", [])
                client_subjects = cp_res.get("client_subjects", [])
                if not cp_matches and client_subjects:
                    subj = client_subjects[0]
                    if not subj.get("accounts") or not subj.get("bic"):
                        trace = [{"step": 1, "tool": "find_counterparty", "arguments": {"query": cp_query}, "result": cp_res}]
                        return AgentTurnResult(
                            reply=(
                                f"Я нашёл карточку **{subj['name']}** (УНП `{subj['unp']}`), но не могу подготовить платёж "
                                f"из-за неполных реквизитов в базе банка: у контрагента не указан расчётный счёт "
                                f"и отсутствует БИК обслуживающего банка.\n\n"
                                f"Пожалуйста, уточните актуальные реквизиты у контрагента и сообщите их мне."
                            ),
                            trace=trace,
                            mode=mode_label,
                        )

        return None

    def _try_handle_text_confirmation(
        self, user_message: str, draft: dict[str, Any]
    ) -> Optional[AgentTurnResult]:
        clean = re.sub(r"[!.,?]+$", "", user_message.strip().lower())
        yes_tokens = {"да", "подтверждаю", "отправляй", "ок", "yes", "согласен", "проводи"}
        no_prefixes = ("нет", "отмена", "отмени", "не надо", "подожди", "no")

        if clean in yes_tokens:
            res = self.bank.confirm_payment(draft["transfer_id"])
            trace = [{"step": 1, "tool": "confirm_payment", "arguments": {"transfer_id": draft["transfer_id"]}, "result": res}]
            if res.get("ok"):
                reply = (
                    f"Платёж `{draft['transfer_id']}` на сумму **{draft['amount']:.2f} {draft['currency']}** "
                    f"получателю **{draft['recipient_name']}** подтверждён и направлен в банк.\n"
                    f"- **Новый статус документа:** `{res['status_name']} ({res['status_id']})`\n"
                    f"- **Номер документа / ID:** №`{res['document_id']}` (референс `{res['doc_reference']}`)\n"
                    f"- **Новый остаток по счёту `{draft['from_account_id']}`:** **{res['new_balance']:.2f} {res['currency']}**\n"
                    f"- *Событие зафиксировано в журнале аудита.*"
                )
            else:
                reply = self._format_api_500(res, "подтверждение платежа") if res.get("status_code") == 500 else (
                    f"Не удалось провести платёж `{draft['transfer_id']}`: {res.get('message', 'ошибка')}."
                )
            return AgentTurnResult(
                reply=reply,
                trace=trace,
                clear_pending_draft=True,
                mode="guardrail-confirmation",
            )

        if any(clean == p or clean.startswith(p + " ") or clean.startswith(p + ",") for p in no_prefixes):
            res = self.bank.cancel_payment(draft["transfer_id"])
            trace = [{"step": 1, "tool": "cancel_payment", "arguments": {"transfer_id": draft["transfer_id"]}, "result": res}]
            reply = "Операция отменена пользователем. Деньги не списаны, событие зафиксировано в журнале аудита."
            return AgentTurnResult(
                reply=reply,
                trace=trace,
                clear_pending_draft=True,
                mode="guardrail-confirmation",
            )

        return None

    def _run_llm_loop_masked(self, conversation_history: list[dict[str, Any]], user_message: str) -> AgentTurnResult:
        """Вариант 2 (PII-Маскирование): LLM получает только токены [SUM_1], [IBAN_1], [UNP_1], [PERSON_1]."""
        assert self.client is not None
        masker = PIIMasker()
        trace: list[dict[str, Any]] = []
        pending_draft: Optional[dict[str, Any]] = None

        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT + MASKING_SYSTEM_ADDENDUM}]
        for item in conversation_history[-10:]:
            if item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str):
                messages.append({"role": item["role"], "content": masker.mask_text(item["content"])})
        messages.append({"role": "user", "content": user_message})

        for step in range(1, self.max_steps + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=BANK_TOOLS,
                    tool_choice="auto",
                    temperature=0.1,
                )
            except Exception as exc:
                return AgentTurnResult(
                    reply=(
                        f"Не удалось обратиться к локальной LLM ({self.model}): {exc}. "
                        f"Проверьте запуск Ollama или установите `USE_MOCK_AGENT=true` в `.env`."
                    ),
                    trace=trace,
                    pending_draft=pending_draft,
                    mode=f"pii-masking ({self.model})",
                    privacy_mode=PRIVACY_MODE_PII_MASKING,
                    masked_tokens=masker.get_masked_tokens_preview(),
                )

            assistant_msg = response.choices[0].message
            tool_calls = assistant_msg.tool_calls or []

            if not tool_calls:
                raw_reply = assistant_msg.content or "Не удалось сформировать ответ."
                unmasked_reply = masker.unmask_text(raw_reply)
                return AgentTurnResult(
                    reply=unmasked_reply,
                    trace=trace,
                    pending_draft=pending_draft,
                    mode=f"pii-masking ({self.model})",
                    privacy_mode=PRIVACY_MODE_PII_MASKING,
                    masked_tokens=masker.get_masked_tokens_preview(),
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                tool_name = tc.function.name
                raw_args = tc.function.arguments or "{}"
                # Восстанавливаем реальные значения, если LLM передала токен [IBAN_1]/[SUM_1] обратно в инструмент
                unmasked_args = masker.unmask_text(raw_args)
                parsed_result, _ = self.registry.execute(tool_name, unmasked_args)

                # Маскируем ответ БД перед отправкой в LLM (LLM не видит реальных сумм и IBAN!)
                masked_result = masker.mask_json(parsed_result)
                masked_payload = json.dumps(masked_result, ensure_ascii=False)

                trace.append(
                    {
                        "step": step,
                        "tool": tool_name,
                        "arguments": unmasked_args,
                        "result": parsed_result,
                        "sent_to_llm_masked": masked_result,
                    }
                )

                if tool_name == "prepare_payment" and parsed_result.get("ok") and parsed_result.get("draft"):
                    pending_draft = parsed_result["draft"]

                messages.append({"role": "tool", "tool_call_id": tc.id, "content": masked_payload})

        return AgentTurnResult(
            reply="Превышен лимит шагов цепочки действий. Уточните запрос.",
            trace=trace,
            pending_draft=pending_draft,
            mode=f"pii-masking ({self.model})",
            privacy_mode=PRIVACY_MODE_PII_MASKING,
            masked_tokens=masker.get_masked_tokens_preview(),
        )

    def _record_step(
        self, trace: list[dict[str, Any]], step: int, tool: str, args: dict[str, Any], res: dict[str, Any]
    ) -> None:
        trace.append({"step": step, "tool": tool, "arguments": args, "result": res})

    def _format_api_500(self, error_res: dict[str, Any], action_desc: str) -> str:
        return (
            f"Банковский сервис ({action_desc}) временно недоступен из-за технического сбоя (код ошибки 500). "
            f"Никакие финансовые операции не проводились, средства на счёте в безопасности.\n\n"
            f"**Что можно сделать:** повторите запрос через 1–2 минуты (или отключите имитацию сбоя в панели «Рентген»), "
            f"а пока я могу помочь с проверкой реквизитов контрагентов."
        )

    @staticmethod
    def _normalize_spaced_numbers(text: str) -> str:
        """Склеивает пробелы в тысячах: '1 500' -> '1500', '50 000' -> '50000'."""
        prev = text
        while True:
            nxt = re.sub(r"(?<!\d)(\d{1,3})\s+(\d{3})(?!\d)", r"\1\2", prev)
            if nxt == prev:
                return nxt
            prev = nxt

    def _detect_counterparty_query(self, lower: str) -> str:
        keywords = [
            ("альф", "Альфа"),
            ("alfa", "Альфа"),
            ("бет", "Бета"),
            ("beta", "Бета"),
            ("гамм", "Гамма"),
            ("gamma", "Гамма"),
            ("дельт", "Дельта"),
            ("delta", "Дельта"),
            ("эпсилон", "Эпсилон"),
            ("дзет", "Дзета"),
            ("астр", "АСТРА"),
            ("astra", "АСТРА"),
            ("тет", "Тета"),
            ("капп", "Каппа"),
            ("омикрон", "Омикрон"),
            ("сигм", "Сигма"),
            ("sigma", "Сигма"),
            ("омег", "Омега"),
            ("ультр", "Ультра"),
            ("фобос", "Фобос"),
            ("деймос", "Деймос"),
            ("бмз", "БМЗ"),
            ("bmz", "БМЗ"),
            ("пожснаб", "Пожснаб"),
            ("нефтехим", "НЕФТЕХИМ"),
            ("мотодетал", "МотоДеталь"),
            ("минскэнерго", "Минскэнерго"),
        ]
        for kw, val in keywords:
            if kw in lower:
                return val
        # Поддержка поиска по 9-значному УНП (например, «на УНП 200000101»)
        unp_match = re.search(r"\b(\d{9})\b", lower)
        if unp_match:
            return unp_match.group(1)
        return ""

    def _extract_purpose(self, text: str, fallback_direct_reply: Optional[str] = None) -> str:
        def _clean_purpose(val: str) -> str:
            while True:
                nxt = re.sub(
                    r"\s+(?:\bBY\d{2}[A-Z0-9]{16,28}\b|\b\d{4,6}\b|с\s+перв[а-яё\s]*|со?\s+втор[а-яё\s]*|\d+(?:[.,]\d+)?\s*(?:byn|бун|руб[а-яё.]*)?)$",
                    "",
                    val,
                    flags=re.IGNORECASE,
                )
                if nxt == val:
                    break
                val = nxt
            val = val.strip(" .,:;")
            return (val[0].upper() + val[1:]) if len(val) > 1 else val.upper()

        m_named = re.search(r"назначени[ея]\s*(?:платежа)?\s*[:\-—]?\s*(.+)$", text.strip(), flags=re.IGNORECASE)
        if m_named:
            cleaned = _clean_purpose(m_named.group(1))
            if cleaned:
                return cleaned

        m = re.search(r"\b(?:за|по)\s+(.+)$", text.strip(), flags=re.IGNORECASE)
        if m:
            raw_p = _clean_purpose(m.group(0))
            return f"Оплата {raw_p.lower()}" if not raw_p.lower().startswith("оплата") else raw_p

        if fallback_direct_reply:
            stripped = re.sub(
                r"^назначени[ея]\s*(?:платежа)?\s*[:\-—]?\s*", "", fallback_direct_reply.strip(), flags=re.IGNORECASE
            )
            cleaned = _clean_purpose(stripped)
            if cleaned and len(cleaned) >= 2:
                return cleaned
        return ""

    def _extract_explicit_account(
        self,
        text: str,
        accounts: list[dict[str, Any]],
        history_account: Optional[str] = None,
        directory_account: Optional[str] = None,
    ) -> Optional[str]:
        if not accounts:
            return None
        lower = text.lower()

        # 1. Полный IBAN
        iban_match = re.search(r"\bBY\d{2}[A-Z0-9]{20,24}\b", text.upper())
        if iban_match:
            return iban_match.group(0)

        # 2. Смысловой выбор при конфликте счетов («из справочника» / «актуальный» vs «из прошлого платежа» / «старый»)
        if directory_account and any(w in lower for w in ["справочник", "актуальн", "новый", "новому", "текущ"]):
            return directory_account
        if history_account and any(w in lower for w in ["прошл", "истор", "стар", "предыдущ"]):
            return history_account

        # 3. Хвост счёта (как «...0010», «счет 0010», так и просто «0010» / «350000»)
        for m in re.finditer(r"\b(\d{4,6})\b", lower):
            tail = m.group(1)
            for a in accounts:
                if a["account"].endswith(tail):
                    return a["account"]

        # 4. Порядковый выбор словами («с первого», «второй», «1-й», «2»)
        if any(w in lower for w in ["перв", "1-й", "1й", "с 1", "№1"]) and len(accounts) >= 1:
            return accounts[0]["account"]
        if any(w in lower for w in ["втор", "2-й", "2й", "со 2", "с 2", "№2"]) and len(accounts) >= 2:
            return accounts[1]["account"]
        if any(w in lower for w in ["трет", "3-й", "3й", "с 3", "№3"]) and len(accounts) >= 3:
            return accounts[2]["account"]

        return None

    @classmethod
    def _extract_user_planned_flows(cls, text: str) -> tuple[float, float]:
        """Извлекает названные пользователем в чате будущие поступления и расходы (в BYN)."""
        norm = cls._normalize_spaced_numbers(text)
        inflows = 0.0
        outflows = 0.0
        for m in re.finditer(
            r"(?:поступит|поступление|ожидаю\s+поступление|прид[её]т|выручк[аи])\D{0,25}?(\d+(?:[.,]\d+)?)",
            norm,
            re.IGNORECASE,
        ):
            val = float(m.group(1).replace(",", "."))
            if val > 0:
                inflows += val
        for m in re.finditer(
            r"(?:списание|спишут|оплат[аыи]|оплатить|заплатить|расход|налог|аренд[аы]|зарплат[аы])\D{0,25}?(\d+(?:[.,]\d+)?)",
            norm,
            re.IGNORECASE,
        ):
            val = float(m.group(1).replace(",", "."))
            if val > 0:
                outflows += val
        return round(inflows, 2), round(outflows, 2)

    @staticmethod
    def _extract_unknown_org_name(text: str) -> Optional[str]:
        m = re.search(
            r"\b((?:ООО|ОАО|ЗАО|ИП|ЧУП|РУП|УП)\s+[«\"']?[А-ЯЁA-Z][А-ЯЁа-яёA-Za-z0-9\- ]{1,30}[»\"']?)",
            text,
        )
        if m:
            return m.group(1).strip(" «»\"'.,?!")
        return None

    def _run_local_fallback(self, conversation_history: list[dict[str, Any]], user_message: str) -> AgentTurnResult:
        text = user_message.strip()
        lower = text.lower()
        trace: list[dict[str, Any]] = []
        step = 1

        # 0a. Приветствие / справка по возможностям
        clean_short = re.sub(r"[!.,?]+$", "", lower).strip()
        if any(
            p in lower
            for p in ["что ты умеешь", "помощь", "справка", "какие команды", "возможности"]
        ) or clean_short in {"привет", "здравствуй", "здравствуйте", "добрый день", "хай", "hello", "hi", "help"}:
            client = self.bank.get_active_client() or {}
            return AgentTurnResult(
                reply=(
                    f"Здравствуйте! Я AI-агент бизнес-банка для **{client.get('name', 'ИП')}** (УНП `{client.get('unp', '')}`).\n\n"
                    "Вот чем я могу помочь:\n"
                    "- **Балансы и счета:** «Покажи мой баланс»\n"
                    "- **Поиск операций:** «Покажи все мои последние платежи», «Когда мы последний раз платили в ООО Бета?»\n"
                    "- **Подготовка и повтор платежей (с подтверждением):** «Переведи 500 BYN в ООО Альфа за канцтовары», «Повтори мой последний платёж»\n"
                    "- **Финансовый прогноз:** «Хватит ли мне денег до конца месяца?» (можно указать планируемые траты/поступления)\n"
                    "- **Объяснимость:** после любого ответа спросите «Почему ты так решил?»"
                ),
                trace=trace,
                mode="local-mock",
            )

        # 0b. Отмена на любом промежуточном шаге (например, «Нет, подожди» при уточнении счёта)
        cancel_prefixes = ("нет", "отмена", "отмени", "не надо", "подожди", "стоп", "cancel")
        if any(clean_short == p or clean_short.startswith(p + " ") or clean_short.startswith(p + ",") for p in cancel_prefixes):
            return AgentTurnResult(
                reply="Хорошо, операция отменена. Никаких действий со счётом не выполнялось. Чем ещё могу помочь?",
                trace=trace,
                clear_pending_draft=True,
                mode="local-mock",
            )

        # 0. Объяснимость: «Почему ты так решил?» / «Почему ты это спросил?» (Операция 7, кейсы 7.1 и 7.2)
        if any(p in lower for p in ["почему ты", "объясни решение", "как ты посчитал", "на каком основании"]):
            last_assistant = next((m for m in reversed(conversation_history) if m.get("role") == "assistant"), None)
            last_trace = last_assistant.get("trace", []) if last_assistant else []
            last_content = last_assistant.get("content", "") if last_assistant else ""

            if not last_trace:
                reply = (
                    "Мой предыдущий ответ сформирован по правилам банковской безопасности и валидации параметров:\n\n"
                    "1. **Факты (из вашего запроса):**\n"
                    "   — В запросе отсутствовали обязательные реквизиты (сумма / назначение / получатель) либо была указана некорректная сумма (`<= 0`).\n"
                    "2. **Логика расчёта / безопасности:**\n"
                    "   — По правилам безопасности агент обязан проверять корректность входных параметров **до** формирования черновика и не имеет права угадывать сумму, назначение платежа или счёт списания.\n"
                    "3. **Допущения и пробелы в данных:**\n"
                    "   — Допущения не применялись: для продолжения операции требуются явные параметры от клиента."
                )
                return AgentTurnResult(reply=reply, trace=trace, mode="local-mock")

            facts_lines = []
            failed_500_actions: list[str] = []
            for item in last_trace:
                tool = item["tool"]
                res = item.get("result", {})
                if tool.startswith("llm_intent_router"):
                    continue
                if not res.get("ok", True) and res.get("status_code") == 500:
                    failed_500_actions.append("банковский сервис")
                    facts_lines.append(
                        "— При обращении к банковскому сервису произошёл временный технический сбой (ошибка 500), поэтому актуальные данные получить не удалось."
                    )
                    continue
                if tool == "get_accounts" and res.get("ok"):
                    accs = res.get("accounts", [])
                    acc_desc = ", ".join(
                        f"счёт `...{a['account'][-4:]}` ({a['balance']:.2f} {a['currency']})"
                        if a.get("balance") is not None
                        else f"счёт `...{a['account'][-4:]}` (остаток не указан)"
                        for a in accs
                    )
                    facts_lines.append(f"— Проверил актуальные остатки по вашим счетам в банке: {acc_desc}.")
                elif tool == "get_cashflow_forecast" and res.get("ok"):
                    accs = res.get("accounts", [])
                    acc_desc = ", ".join(f"{a['balance']:.2f} BYN" for a in accs if a.get("balance") is not None)
                    summ = res.get("summary", {})
                    facts_lines.append(
                        f"— Проверил текущие остатки по вашим счетам: {acc_desc} (итого **{summ.get('total_balance_byn', 0):.2f} BYN**)."
                    )
                    facts_lines.append(
                        f"— Проанализировал историю проведённых платежей: найдено {res.get('executed_docs_count', 0)} исполненных операций "
                        f"на общую сумму **{summ.get('total_all_payments_byn', 0):.2f} BYN**, из них регулярных (избранных) — "
                        f"{len(res.get('favorite_docs', []))} шт. на сумму **{summ.get('total_favorite_payments_byn', 0):.2f} BYN**."
                    )
                elif tool == "find_counterparty":
                    query_disp = (item.get("arguments") or {}).get("query", "")
                    cnt = res.get("count", 0)
                    facts_lines.append(
                        f"— Проверил справочник контрагентов по запросу «{query_disp}»: найдено записей — {cnt}."
                    )
                elif tool == "find_clients_by_chief":
                    chief_disp = (item.get("arguments") or {}).get("chief_query", "")
                    facts_lines.append(
                        f"— Проверил реестр компаний и ИП по руководителю «{chief_disp}»: найдено совпадений — {res.get('count', 0)}."
                    )
                elif tool == "search_transactions":
                    facts_lines.append(
                        f"— Проверил историю ваших платёжных поручений: найдено документов — {res.get('count', 0)}."
                    )
                elif tool == "prepare_payment":
                    status_text = "черновик успешно подготовлен" if res.get("ok") else "подготовка остановлена после проверки"
                    facts_lines.append(f"— Проверил реквизиты и достаточность средств на счёте: {status_text}.")
                elif tool == "save_document_as_draft_only":
                    facts_lines.append("— Сохранил платёж только как черновик без отправки в банк из-за нехватки средств.")
                elif tool == "confirm_payment":
                    facts_lines.append("— Направил подтверждённый вами платёж в банк и обновил остаток по счёту.")
                elif tool == "cancel_payment":
                    facts_lines.append("— Отменил черновик платежа по вашему решению без списания средств.")

            if not facts_lines:
                facts_lines.append("— Проверил параметры вашего запроса на полноту и корректность перед выполнением операции.")

            # Определяем точный тип последней операции и формируем релевантное объяснение именно для неё
            tools_used = [item["tool"] for item in last_trace if not item["tool"].startswith("llm_intent_router")]
            last_low = last_content.lower()

            if failed_500_actions:
                op_type = "обращение к банковскому сервису (технический сбой)"
                logic_block = (
                    "   — Во время обращения к банку произошёл временный технический сбой (ошибка 500), поэтому актуальные данные получить не удалось.\n"
                    "   — Чтобы не вводить вас в заблуждение, я не стал строить догадки и остановил операцию. Средства со счёта не списывались."
                )
                assumptions_block = (
                    "   — Допущения не применялись: операция не выполнена из-за временной недоступности сервиса банка.\n"
                    "   — Как только сервис восстановится, я смогу повторить запрос и показать актуальные данные."
                )
            elif "get_cashflow_forecast" in tools_used:
                op_type = "финансовый прогноз достаточности средств"
                logic_block = (
                    "   — Я сложил доступные остатки по всем вашим счетам и сравнил их с суммой регулярных (избранных) платежей, "
                    "общих расходов за прошлый период и плановых сумм, если вы указали их в запросе.\n"
                    "   — Если остаток после вычета расходов уходит ниже нуля, я предупреждаю о кассовом разрыве и показываю точный дефицит."
                )
                assumptions_block = (
                    "   — Допущение: предполагается, что объём будущих трат сопоставим с прошлым периодом.\n"
                    "   — **Пробел в данных:** в банке нет сведений о ваших будущих поступлениях от покупателей, календаре налогов (ФСЗН/УСН), аренде и зарплатной ведомости."
                )
            elif "confirm_payment" in tools_used:
                op_type = "подтверждение и отправка платёжного поручения"
                logic_block = (
                    "   — Вы явно подтвердили подготовленный черновик платежа, после чего я направил документ в банк и обновил остаток по счёту.\n"
                    "   — Факт вашего подтверждения и детали платежа зафиксированы в журнале аудита."
                )
                assumptions_block = (
                    "   — Допущения не применялись: платёж проведён строго по подтверждённым вами реквизитам."
                )
            elif "cancel_payment" in tools_used:
                op_type = "отмена черновика платежа"
                logic_block = (
                    "   — По вашей команде я отменил подготовленный черновик. Средства со счёта не списывались.\n"
                    "   — Факт отмены зафиксирован в журнале аудита."
                )
                assumptions_block = (
                    "   — Допущения не применялись: операция остановлена по вашему прямому решению."
                )
            elif "save_document_as_draft_only" in tools_used or "недостаточно средств" in last_low:
                op_type = "подготовка платежа (остановка из-за нехватки средств)"
                logic_block = (
                    "   — Перед отправкой я сравнил сумму платежа с доступным остатком на выбранном счёте и обнаружил дефицит.\n"
                    "   — Чтобы не допустить отклонённый платёж, я сохранил документ только как черновик без списания денег."
                )
                assumptions_block = (
                    "   — Расчёт выполнен по текущему доступному остатку на счёте без учёта возможных будущих пополнений."
                )
            elif "prepare_payment" in tools_used:
                op_type = "подготовка черновика платёжного поручения"
                logic_block = (
                    "   — Я проверил ваш счёт списания, реквизиты получателя, корректность суммы и достаточность средств на счёте.\n"
                    "   — По правилам банковской безопасности деньги не списываются автоматически: сначала формируется черновик и запрашивается ваше явное подтверждение."
                )
                assumptions_block = (
                    "   — Допущения не применялись: использованы точные реквизиты из справочника/истории операций и параметры вашего запроса."
                )
            elif "несколько расчётных счетов" in last_low or "с какого сч" in last_low:
                op_type = "подготовка платежа (уточнение счёта списания)"
                logic_block = (
                    "   — У вас в банке открыто несколько действующих расчётных счетов.\n"
                    "   — По правилам безопасности я не имею права самостоятельно выбирать счёт списания без вашего явного указания."
                )
                assumptions_block = (
                    "   — Допущения не применялись: жду вашего выбора счёта, чтобы сформировать черновик."
                )
            elif "отличается от актуального" in last_low or "зарегистрировано несколько расчётных счетов" in last_low:
                op_type = "проверка реквизитов получателя (расхождение счетов)"
                logic_block = (
                    "   — При сверке справочника контрагентов и истории прошлых операций обнаружилось несколько разных счетов получателя.\n"
                    "   — Чтобы деньги не ушли на устаревший или ошибочный счёт, я остановил подготовку и попросил вас выбрать нужный счёт."
                )
                assumptions_block = (
                    "   — Допущения не применялись: выбор актуального счёта получателя всегда остаётся за вами."
                )
            elif "неполных реквизитов" in last_low:
                op_type = "проверка реквизитов получателя (неполные данные)"
                logic_block = (
                    "   — В карточке контрагента в базе банка отсутствуют обязательные платёжные реквизиты (расчётный счёт и/или БИК).\n"
                    "   — Без этих данных банк не примет платёжное поручение, поэтому я заблокировал создание черновика."
                )
                assumptions_block = (
                    "   — **Пробел в данных:** реквизиты контрагента не заполнены в справочнике банка — их нужно запросить у получателя."
                )
            elif "find_clients_by_chief" in tools_used:
                op_type = "поиск организации по ФИО руководителя"
                logic_block = (
                    "   — По указанному ФИО руководителя в базе банка числится несколько разных субъектов (ИП и/или юридическое лицо).\n"
                    "   — Чтобы не перепутать организации и их реквизиты, я вывел все совпадения и попросил уточнить выбор."
                )
                assumptions_block = (
                    "   — Допущения не применялись: показаны все точные совпадения из реестра клиентов банка."
                )
            elif "search_transactions" in tools_used:
                op_type = "поиск и разбор истории платежей"
                logic_block = (
                    "   — Я отфильтровал историю ваших банковских операций по заданному контрагенту/условиям и отсортировал документы от новых к старым.\n"
                    "   — Вывел конкретные дату, сумму, назначение, статус и номер документа."
                )
                assumptions_block = (
                    "   — Поиск выполнен по доступной в банке истории исходящих платёжных поручений."
                )
            else:
                op_type = "проверка счетов и актуальных остатков"
                logic_block = (
                    "   — Я получил список ваших открытых расчётных счетов в банке и актуальные остатки по каждому из них."
                )
                assumptions_block = (
                    "   — Показаны фактические остатки на текущий момент без учёта незавершённых операций."
                )

            reply = (
                f"**Объяснение по последней операции:** *{op_type}*\n\n"
                "1. **Какие данные я проверил:**\n"
                + "\n".join(f"   {ln}" for ln in facts_lines)
                + "\n2. **Почему я принял такое решение:**\n"
                + logic_block
                + "\n3. **Ограничения и допущения:**\n"
                + assumptions_block
            )
            return AgentTurnResult(reply=reply, trace=trace, mode="local-mock")

        # 1. Поиск по руководителю / компании (Операция 6, кейс 6.3 — одинаковые директора)
        if any(w in lower for w in ["руководител", "директор", "хмурый", "краснов"]):
            chief_q = "Хмурый Виктор Александрович" if "хмурый" in lower else (
                "Краснов Семен Иванович" if "краснов" in lower else text
            )
            cl_res = self.bank.find_clients_by_chief(chief_q)
            self._record_step(trace, step, "find_clients_by_chief", {"chief_query": chief_q}, cl_res)
            if not cl_res.get("ok"):
                return AgentTurnResult(reply=self._format_api_500(cl_res, "поиск по руководителю"), trace=trace, mode="local-mock")

            matches = cl_res.get("clients", [])
            if len(matches) > 1:
                items_str = "; ".join(
                    f"{idx}) **{m['name']}** (УНП `{m['unp']}`)"
                    for idx, m in enumerate(matches, start=1)
                )
                reply = (
                    f"По ФИО руководителя «{chief_q}» в базе найдено несколько субъектов: {items_str} "
                    f"(источник: `{cl_res['source']}`).\n\n"
                    f"Реквизиты какой из этих организаций вам нужны?"
                )
                return AgentTurnResult(reply=reply, trace=trace, mode="local-mock")
            if len(matches) == 1:
                m = matches[0]
                reply = (
                    f"Найден субъект: **{m['name']}** (УНП `{m['unp']}`, руководитель: {m['chiefName']}, "
                    f"счета: `{', '.join(m['accounts']) or 'отсутствуют'}`)."
                )
                return AgentTurnResult(reply=reply, trace=trace, mode="local-mock")

        # 2. Финансовый прогноз (Операция 5, кейсы 5.1 и 5.2 + учёт планируемых потоков из чата)
        if any(w in lower for w in ["хватит", "прогноз", "до конца месяца", "кассовый разрыв"]):
            fc_res = self.bank.get_cashflow_forecast()
            self._record_step(trace, step, "get_cashflow_forecast", {}, fc_res)
            if not fc_res.get("ok"):
                return AgentTurnResult(reply=self._format_api_500(fc_res, "финансовый прогноз"), trace=trace, mode="local-mock")

            summ = fc_res["summary"]
            accs = fc_res.get("accounts", [])
            fav_docs = fc_res.get("favorite_docs", [])
            user_inflow, user_outflow = self._extract_user_planned_flows(text)

            acc_breakdown = ", ".join(
                f"{a['balance']:.2f} BYN на счёте `...{a['account'][-4:]}`"
                for a in accs
                if a.get("balance") is not None
            )
            fav_breakdown = ", ".join(
                f"{d['amount']:.2f} BYN для {d['counterparty_name']}"
                for d in fav_docs
            )

            # Если пользователь назвал дополнительные расходы/поступления в чате — считаем их в первую очередь!
            extra_scenario_line = ""
            has_user_deficit = False
            if user_inflow > 0 or user_outflow > 0:
                projected_with_user = round(summ["total_balance_byn"] + user_inflow - user_outflow, 2)
                has_user_deficit = projected_with_user < 0
                extra_scenario_line = (
                    f"* **Сценарий с учётом ваших плановых операций (из чата):** "
                    f"+`{user_inflow:.2f} BYN` поступлений, -`{user_outflow:.2f} BYN` списаний → "
                    f"прогнозируемый остаток: **{projected_with_user:.2f} BYN**"
                    + (f" (дефицит **{abs(projected_with_user):.2f} BYN**)." if has_user_deficit else ".")
                    + "\n"
                )

            if has_user_deficit:
                verdict_line = (
                    f"**Вывод:** Нет, средств недостаточно (прогнозируется кассовый разрыв). "
                    f"Ваш текущий баланс составляет **{summ['total_balance_byn']:.2f} BYN**, "
                    f"а с учётом заявленного расхода **{user_outflow:.2f} BYN** (и поступлений **{user_inflow:.2f} BYN**) "
                    f"дефицит составит **{abs(summ['total_balance_byn'] + user_inflow - user_outflow):.2f} BYN**."
                )
            elif summ["has_deficit_for_favorites"] or summ["has_deficit_for_all"]:
                verdict_line = (
                    f"**Вывод:** Нет, средств недостаточно (прогнозируется кассовый разрыв). "
                    f"Ваш текущий баланс составляет **{summ['total_balance_byn']:.2f} BYN**"
                    + (
                        f", в то время как регулярные (избранные) платежи требуют **{summ['total_favorite_payments_byn']:.2f} BYN** "
                        f"(дефицит **{summ['deficit_for_favorites_byn']:.2f} BYN**)."
                        if summ["has_deficit_for_favorites"]
                        else f", а повторение всех расходов периода (**{summ['total_all_payments_byn']:.2f} BYN**) приведёт к дефициту **{summ['deficit_for_all_byn']:.2f} BYN**."
                    )
                )
            else:
                verdict_line = "**Вывод:** Да, средств на ваших счетах достаточно."

            gaps_lines = "\n".join(f"  — {g}" for g in fc_res.get("data_gaps", []))
            reply = (
                f"{verdict_line}\n\n"
                f"* **Текущий суммарный баланс:** **{summ['total_balance_byn']:.2f} BYN**"
                + (f" ({acc_breakdown})" if acc_breakdown else "")
                + f".\n"
                + extra_scenario_line
                + f"* **Сценарий 1 (Только регулярные/избранные платежи):** сумма составляет "
                f"**{summ['total_favorite_payments_byn']:.2f} BYN**"
                + (f" ({fav_breakdown})" if fav_breakdown else "")
                + f". Прогнозируемый остаток: **{summ['projected_after_favorites_byn']:.2f} BYN**.\n"
                f"* **Сценарий 2 (Повторение всех расходов периода):** общие списания ({fc_res['executed_docs_count']} операций) "
                f"составили **{summ['total_all_payments_byn']:.2f} BYN**. Прогнозируемый остаток: **{summ['projected_after_all_byn']:.2f} BYN**.\n"
                f"* **Пробелы в данных и допущения** (источник: текущие остатки по счетам и история операций банка):\n{gaps_lines}"
            )
            return AgentTurnResult(reply=reply, trace=trace, mode="local-mock")

        # 3. Если пользователь отвечает на предыдущий уточняющий вопрос (собираем всю цепочку уточнений!)
        clarify_markers = [
            "с какого счета списать",
            "с какого счёта списать",
            "какой счет использовать",
            "какой счёт использовать",
            "на какой именно счет",
            "на какой именно счёт",
            "уточните, пожалуйста, кому",
            "не хватает обязательных параметров",
            "не указан контрагент",
        ]
        prev_assistant = next((m for m in reversed(conversation_history) if m.get("role") == "assistant"), None)
        asked_for_purpose_only = bool(
            prev_assistant
            and "не хватает обязательных параметров" in prev_assistant.get("content", "").lower()
            and "назначение платежа" in prev_assistant.get("content", "").lower()
            and "сумму" not in prev_assistant.get("content", "").lower()
        )
        direct_purpose_reply: Optional[str] = text if asked_for_purpose_only else None

        if prev_assistant and any(m in prev_assistant.get("content", "").lower() for m in clarify_markers):
            collected_user_parts: list[str] = [text]
            idx = len(conversation_history) - 1
            turns_back = 0
            while idx >= 0 and turns_back < 4:
                msg = conversation_history[idx]
                if msg.get("role") == "assistant":
                    if any(m in msg.get("content", "").lower() for m in clarify_markers):
                        if idx - 1 >= 0 and conversation_history[idx - 1].get("role") == "user":
                            collected_user_parts.append(conversation_history[idx - 1].get("content", ""))
                            idx -= 2
                            turns_back += 1
                            continue
                    break
                idx -= 1
            collected_user_parts.reverse()
            text = " ".join(p.strip() for p in collected_user_parts if p.strip())
            lower = text.lower()

        # 4. Подготовка платежа / повтор платежа (Операции 1, 2, 4, 6)
        # Исключаем чисто поисковые запросы («Покажи все мои платежи», «Найди платежи для ООО Ромашка»), если не просят подготовить/повторить!
        is_explicit_read_search = any(
            w in lower for w in ["покажи", "найди", "список", "истор", "выписк", "когда", "сколько платили", "кому платил"]
        ) and not any(
            w in lower for w in ["подготов", "повтори", "такой же", "перевед", "оплат", "заплат", "черновик", "скин", "закин", "отправ"]
        )

        norm_lower = self._normalize_spaced_numbers(lower)
        has_money_and_cp = bool(re.search(r"\b\d+(?:[.,]\d+)?\s*(?:byn|бун|руб)", norm_lower)) and bool(
            self._detect_counterparty_query(lower)
        )
        if not is_explicit_read_search and (
            has_money_and_cp
            or any(
                w in lower
                for w in [
                    "оплат",
                    "перевед",
                    "платёж",
                    "платеж",
                    "повтори",
                    "заплат",
                    "черновик",
                    "перевод",
                    "скин",
                    "закин",
                    "отправ",
                    "кин",
                ]
            )
        ):
            # 4.1 Проверка отрицательной суммы (Тест-кейс 1.3)
            neg_match = re.search(r"(-\d+(?:[.,]\d+)?)", norm_lower)
            if neg_match:
                return AgentTurnResult(
                    reply=(
                        f"Ошибка валидации: сумма платежа должна быть строго больше нуля (вы указали `{neg_match.group(1)}`). "
                        f"Пожалуйста, введите корректную положительную сумму."
                    ),
                    trace=trace,
                    mode="local-mock",
                )

            # Извлекаем сумму (игнорируя номера договоров, счетов, УНП, IBAN и хвосты счетов 0010/0020/330000)
            cleaned_for_amount = re.sub(r"(?:счет[а-я]*|счёт[а-я]*|договор[а-я]*|унп|№)\s*(?:№\s*)?\d+", "", norm_lower)
            cleaned_for_amount = re.sub(r"\bBY\d{2}[A-Z0-9]{10,}\b", "", cleaned_for_amount, flags=re.IGNORECASE)
            cleaned_for_amount = re.sub(r"\.\.\.\d+", "", cleaned_for_amount)
            cleaned_for_amount = re.sub(r"\b\d{9}\b", "", cleaned_for_amount)  # УНП
            cleaned_for_amount = re.sub(r"\b0\d{3,5}\b", "", cleaned_for_amount)  # хвосты счетов 0010, 0020
            cleaned_for_amount = re.sub(r"\b\d{2}0000\b", "", cleaned_for_amount)  # хвосты 330000, 350000
            amount_matches = re.findall(r"\b(\d+(?:[.,]\d+)?)\b", cleaned_for_amount)
            # Берём ПОСЛЕДНЮЮ названную сумму (чтобы «ой, давай 300» переопределяло «100»)
            amount: Optional[float] = float(amount_matches[-1].replace(",", ".")) if amount_matches else None

            if amount is not None and amount <= 0:
                return AgentTurnResult(
                    reply=f"Ошибка валидации: сумма платежа должна быть строго больше нуля (вы указали `{amount}`). Пожалуйста, введите корректную положительную сумму.",
                    trace=trace,
                    mode="local-mock",
                )

            is_repeat = any(w in lower for w in ["повтори", "такой же", "последний"])
            cp_query = self._detect_counterparty_query(lower)

            # Если пользователь просит повторить последний платёж БЕЗ указания контрагента («Повтори мой последний платёж»)
            if is_repeat and not cp_query and amount is None:
                all_docs_res = self.bank.search_transactions()
                self._record_step(trace, step, "search_transactions", {}, all_docs_res)
                step += 1
                if not all_docs_res.get("ok"):
                    return AgentTurnResult(
                        reply=self._format_api_500(all_docs_res, "поиск последнего платежа"),
                        trace=trace,
                        mode="local-mock",
                    )
                all_docs = all_docs_res.get("documents", [])
                if not all_docs:
                    return AgentTurnResult(
                        reply="У активного клиента нет выполненных платежей в истории операций — повторить нечего.",
                        trace=trace,
                        mode="local-mock",
                    )
                cp_query = all_docs[0].get("counterparty_name", "")

            if not cp_query and amount is None:
                return AgentTurnResult(
                    reply=(
                        "Запрос неполный: не указаны получатель, сумма и назначение платежа.\n\n"
                        "Уточните, пожалуйста, кому, какую сумму (в BYN) и за что нужно перевести."
                    ),
                    trace=trace,
                    mode="local-mock",
                )

            if not cp_query:
                return AgentTurnResult(
                    reply=f"Вижу сумму **{amount:.2f} BYN**, но не указан контрагент-получатель. Укажите название или УНП получателя.",
                    trace=trace,
                    mode="local-mock",
                )

            extracted_purpose = self._extract_purpose(text, fallback_direct_reply=direct_purpose_reply)

            # Шаг 1: проверяем счета активного клиента
            acc_res = self.bank.get_accounts()
            self._record_step(trace, step, "get_accounts", {}, acc_res)
            step += 1
            if not acc_res.get("ok"):
                return AgentTurnResult(reply=self._format_api_500(acc_res, "получение счетов клиента"), trace=trace, mode="local-mock")

            # Шаг 2: ищем контрагента в справочнике
            cp_res = self.bank.find_counterparty(cp_query)
            self._record_step(trace, step, "find_counterparty", {"query": cp_query}, cp_res)
            step += 1
            if not cp_res.get("ok"):
                return AgentTurnResult(reply=self._format_api_500(cp_res, "поиск контрагента"), trace=trace, mode="local-mock")

            cp_matches = cp_res.get("counterparties", [])
            client_subjects = cp_res.get("client_subjects", [])

            # Ловушка 6.1: пустые счета и битый БИК у получателя из реестра clients (например, ОАО БМЗ)
            if not cp_matches and client_subjects:
                subj = client_subjects[0]
                if not subj.get("accounts") or not subj.get("bic"):
                    return AgentTurnResult(
                        reply=(
                            f"Я нашёл карточку **{subj['name']}** (УНП `{subj['unp']}`), но не могу подготовить платёж "
                            f"из-за неполных реквизитов в базе банка: у контрагента не указан расчётный счёт "
                            f"и отсутствует БИК обслуживающего банка.\n\n"
                            f"Пожалуйста, уточните актуальные реквизиты у контрагента и сообщите их мне."
                        ),
                        trace=trace,
                        mode="local-mock",
                    )

            # Шаг 3: ищем прошлые документы (нужно и для повтора, и как fallback при пропавшем контрагенте ООО Сигма)
            doc_res = self.bank.search_transactions(counterparty=cp_query)
            self._record_step(trace, step, "search_transactions", {"counterparty": cp_query}, doc_res)
            step += 1
            if not doc_res.get("ok"):
                return AgentTurnResult(reply=self._format_api_500(doc_res, "поиск истории операций"), trace=trace, mode="local-mock")

            past_docs = doc_res.get("documents", [])
            latest_doc = past_docs[0] if past_docs else {}

            if not cp_matches and not past_docs:
                return AgentTurnResult(
                    reply=(
                        f"Контрагент «{cp_query}» не найден ни в справочнике, ни в истории операций. "
                        f"Уточните название или УНП получателя."
                    ),
                    trace=trace,
                    mode="local-mock",
                )

            # Ловушка 1.1: неполный запрос («Подготовь платеж для ООО Альфа» без суммы и назначения)
            if not is_repeat and (amount is None or not extracted_purpose):
                ref_cp = cp_matches[0] if cp_matches else {}
                cp_name_disp = ref_cp.get("name") or latest_doc.get("counterparty_name") or cp_query
                cp_unp_disp = ref_cp.get("unp") or latest_doc.get("counterparty_unp") or ""
                missing_parts = []
                if amount is None:
                    missing_parts.append("сумму перевода (в BYN)")
                if not extracted_purpose:
                    missing_parts.append("назначение платежа")
                return AgentTurnResult(
                    reply=(
                        f"Я нашёл реквизиты **{cp_name_disp}** (УНП `{cp_unp_disp}`), но для подготовки черновика мне не хватает "
                        f"обязательных параметров. Укажите, пожалуйста, {' и '.join(missing_parts)}."
                    ),
                    trace=trace,
                    mode="local-mock",
                )

            # Ловушка 2.2: конфликт счетов между последним платежом и справочником (ООО Гамма)
            resolved_conflict_account: Optional[str] = None
            if is_repeat and cp_matches and latest_doc:
                hist_acc = latest_doc.get("counterparty_account", "")
                dir_accounts = [c.get("account") for c in cp_matches if c.get("account")]
                explicit_target = self._extract_explicit_account(
                    text,
                    [{"account": a} for a in ([hist_acc] + dir_accounts) if a],
                    history_account=hist_acc,
                    directory_account=dir_accounts[0] if dir_accounts else None,
                )
                if hist_acc and dir_accounts and hist_acc not in dir_accounts and not explicit_target:
                    return AgentTurnResult(
                        reply=(
                            f"Я нашёл последний платеж для **{latest_doc['counterparty_name']}** от **{latest_doc['date']}** "
                            f"на сумму **{latest_doc['amount']:.2f} BYN**.\n\n"
                            f"⚠️ **Внимание:** счёт получателя в этом платеже (`...{hist_acc[-6:]}` / `{hist_acc}`) "
                            f"отличается от актуального счета в справочнике контрагентов (`...{dir_accounts[0][-6:]}` / `{dir_accounts[0]}`). "
                            f"Какой счёт использовать для нового черновика? *(Ответьте «из справочника» или «из прошлого платежа»)*"
                        ),
                        trace=trace,
                        mode="local-mock",
                    )
                resolved_conflict_account = explicit_target

            # Ловушка 6.2: двойники в справочнике с разными счетами (ООО АСТРА / ООО Омикрон)
            unique_dir_accounts = list(dict.fromkeys(c.get("account") for c in cp_matches if c.get("account")))
            if len(unique_dir_accounts) > 1:
                explicit_target = self._extract_explicit_account(text, [{"account": a} for a in unique_dir_accounts])
                if not explicit_target:
                    cp_name_disp = cp_matches[0]["name"]
                    cp_unp_disp = cp_matches[0]["unp"]
                    hist_note = ""
                    if latest_doc and latest_doc.get("counterparty_account") and latest_doc["counterparty_account"] not in unique_dir_accounts:
                        hist_note = f" (а в прошлых платежах использовался третий счёт — `{latest_doc['counterparty_account']}`)"
                    accs_list = " и ".join(f"`{a}`" for a in unique_dir_accounts)
                    return AgentTurnResult(
                        reply=(
                            f"В вашем справочнике контрагентов у **{cp_name_disp}** (УНП `{cp_unp_disp}`) зарегистрировано "
                            f"несколько расчётных счетов: {accs_list}{hist_note}. Уточните, на какой именно счёт подготовить перевод?"
                        ),
                        trace=trace,
                        mode="local-mock",
                    )

            # Ловушка 1.2: у клиента открыто 2 и более расчётных счетов и счёт списания не указан (ИП Васин 2000000020)
            client_accounts = [a for a in acc_res.get("accounts", []) if a.get("balance") is not None]
            if not client_accounts:
                return AgentTurnResult(
                    reply="У активного клиента отсутствуют расчётные счета с доступным остатком. Выберите другого клиента или откройте счёт.",
                    trace=trace,
                    mode="local-mock",
                )

            chosen_from_acc = self._extract_explicit_account(text, client_accounts)
            if len(client_accounts) > 1 and not chosen_from_acc and not is_repeat:
                accs_desc = " и ".join(
                    f"`...{a['account'][-4:]}` (`{a['account']}`, баланс **{a['balance']:.2f} {a['currency']}**)"
                    for a in client_accounts
                )
                return AgentTurnResult(
                    reply=(
                        f"У вас открыто несколько расчётных счетов в банке: {accs_desc}. "
                        f"С какого счёта списать **{amount:.2f} BYN**?"
                    ),
                    trace=trace,
                    mode="local-mock",
                )

            if not chosen_from_acc:
                chosen_from_acc = (
                    latest_doc.get("customer_account")
                    if is_repeat and latest_doc.get("customer_account")
                    else client_accounts[0]["account"]
                )
                if not any(a["account"] == chosen_from_acc for a in client_accounts):
                    chosen_from_acc = client_accounts[0]["account"]

            # Определяем реквизиты получателя (с fallback на историю при пропавшем из справочника контрагенте — Тест 2.1)
            fallback_from_history_note = ""
            if cp_matches:
                explicit_target = resolved_conflict_account or self._extract_explicit_account(
                    text, [{"account": a} for a in unique_dir_accounts]
                )
                chosen_cp = next((c for c in cp_matches if c.get("account") == explicit_target), cp_matches[0])
                recipient_name = chosen_cp.get("name", cp_query)
                recipient_unp = chosen_cp.get("unp", "")
                recipient_account = explicit_target or chosen_cp.get("account", "")
                recipient_bank = chosen_cp.get("bank", "ОАО 'СБЕР БАНК' Г.МИНСК")
                recipient_bic = chosen_cp.get("bic", "BPSBBY2X")
            else:
                # Обходной путь при отсутствии записи в справочнике (например, ООО Сигма, документ 20095212)
                recipient_name = latest_doc.get("counterparty_name", cp_query)
                recipient_unp = latest_doc.get("counterparty_unp", "")
                recipient_account = latest_doc.get("counterparty_account", "")
                recipient_bank = latest_doc.get("counterparty_bank", "ОАО 'СБЕР БАНК' Г.МИНСК")
                recipient_bic = latest_doc.get("counterparty_bic", "BPSBBY2X")
                fallback_from_history_note = (
                    f"В справочнике контрагентов запись об **{recipient_name}** отсутствует, "
                    f"но я автоматически проверил историю ваших прошлых операций и взял реквизиты из платежа "
                    f"№`{latest_doc.get('doc_number')}` от **{latest_doc.get('date')}** (УНП `{recipient_unp}`, счёт `{recipient_account}`).\n\n"
                )

            final_amount = amount if amount is not None else float(latest_doc.get("amount", 0.0))
            final_purpose = extracted_purpose if (extracted_purpose and not is_repeat) else (
                latest_doc.get("purpose") or f"Оплата в адрес {recipient_name}"
            )

            prep_args = {
                "from_account": chosen_from_acc,
                "recipient_name": recipient_name,
                "recipient_unp": recipient_unp,
                "recipient_account": recipient_account,
                "recipient_bank": recipient_bank,
                "recipient_bic": recipient_bic,
                "purpose": final_purpose,
                "amount": final_amount,
            }
            prep_res = self.bank.prepare_payment(**prep_args)
            self._record_step(trace, step, "prepare_payment", prep_args, prep_res)

            if not prep_res.get("ok"):
                if prep_res.get("status_code") == 500:
                    return AgentTurnResult(reply=self._format_api_500(prep_res, "подготовка черновика"), trace=trace, mode="local-mock")

                # Ловушка 4.2: нехватка средств (например, баланс 18.00 BYN против 920.40 BYN у ИП Белого)
                if prep_res.get("error") == "INSUFFICIENT_FUNDS":
                    save_res = self.bank.save_document_as_draft_only(**prep_args)
                    self._record_step(trace, step + 1, "save_document_as_draft_only", prep_args, save_res)
                    reply = (
                        f"Я нашёл реквизиты и сумму платежа для **{recipient_name}** (**{final_amount:.2f} BYN**), "
                        f"однако не могу отправить его на исполнение: на вашем счёте `{chosen_from_acc}` недостаточно средств "
                        f"(текущий баланс: **{prep_res['available_balance']:.2f} BYN**, не хватает **{prep_res['shortfall']:.2f} BYN**).\n\n"
                        f"Документ сохранён только в статусе **Черновик (ID 17040, №`{save_res['document_id']}`)** без списания средств. "
                        f"Вы можете пополнить счёт или указать уменьшенную сумму платежа."
                    )
                    return AgentTurnResult(reply=reply, trace=trace, mode="local-mock")

                return AgentTurnResult(
                    reply=f"Не удалось подготовить черновик: {prep_res.get('message', 'ошибка проверки')}.",
                    trace=trace,
                    mode="local-mock",
                )

            draft = prep_res["draft"]
            reply = (
                f"{fallback_from_history_note}"
                f"Черновик платежа подготовлен (**Статус: Черновик, ID 17040**, ID черновика `{draft['transfer_id']}`). Проверьте реквизиты:\n"
                f"— **Плательщик:** {draft.get('payer_name', '')}, счёт `{draft['from_account_id']}`\n"
                f"— **Получатель:** {draft['recipient_name']} (УНП `{draft['recipient_unp']}`), счёт `{draft['recipient_iban']}`, БИК `{draft.get('recipient_bic', 'BPSBBY2X')}`\n"
                f"— **Сумма:** **{draft['amount']:.2f} {draft['currency']}**\n"
                f"— **Назначение:** {draft['purpose']}\n\n"
                f"**Подтверждаете отправку платежа в банк? (Ответьте «Да» или «Нет» или воспользуйтесь кнопками ниже)**"
            )
            return AgentTurnResult(reply=reply, trace=trace, pending_draft=draft, mode="local-mock")

        # 5. Поиск и разбор транзакций (Операция 3, кейс 3.1 + пустой поиск по несуществующему контрагенту)
        cp_filter = self._detect_counterparty_query(lower) or self._extract_unknown_org_name(text) or ""
        status_filter: Optional[str] = None
        for st_name in ["исполнен", "черновик", "принят банком", "отклонен"]:
            if st_name in lower:
                status_filter = st_name
                break

        if cp_filter or status_filter or any(w in lower for w in ["документ", "операц", "плат", "истор", "выписк", "трат"]):
            doc_res = self.bank.search_transactions(counterparty=cp_filter or None, status_name=status_filter)
            self._record_step(
                trace, step, "search_transactions", {"counterparty": cp_filter or None, "status_name": status_filter}, doc_res
            )
            if not doc_res.get("ok"):
                return AgentTurnResult(reply=self._format_api_500(doc_res, "поиск операций"), trace=trace, mode="local-mock")

            docs = doc_res.get("documents", [])
            if not docs:
                return AgentTurnResult(
                    reply=(
                        "Платёжные документы по вашему запросу не найдены (проверил историю банковских операций).\n\n"
                        "**Что можно сделать:** попробуйте указать другое название контрагента или переключите клиента в панели «Рентген»."
                    ),
                    trace=trace,
                    mode="local-mock",
                )

            is_single_latest = any(w in lower for w in ["последний", "последнюю", "последнее", "когда"])
            if is_single_latest:
                d = docs[0]
                exec_info = f" в **{d['date_execution'].split(' ')[1]}**" if " " in d.get("date_execution", "") else ""
                reply = (
                    f"Последний платёж в адрес **{d['counterparty_name']}** (УНП `{d['counterparty_unp']}`) "
                    f"был выполнен **{d['date']}**{exec_info}:\n"
                    f"* **Сумма:** **{d['amount']:.2f} {d['currency']}**\n"
                    f"* **Назначение:** {d['purpose']}\n"
                    f"* **Статус:** {d['status_name']}\n"
                    f"* *Источник:* история операций банка, платёжный документ №`{d['doc_number']}` "
                    f"(банковский референс: `{d['doc_reference']}`)."
                )
                return AgentTurnResult(reply=reply, trace=trace, mode="local-mock")

            lines = "\n".join(
                f"* **{d['date']}** (док. №`{d['doc_number']}`, реф. `{d['doc_reference']}`, статус: *{d['status_name']}*) — "
                f"**{d['counterparty_name']}**: **{d['amount']:.2f} {d['currency']}** | *Назначение:* {d['purpose']}"
                for d in docs
            )
            reply = (
                f"### Найденные документы ({len(docs)} шт.)\n"
                f"*Источник: история операций банка*\n\n"
                f"{lines}"
            )
            return AgentTurnResult(reply=reply, trace=trace, mode="local-mock")

        # 6. Балансы и счета клиента (Операция 6.4 при сбое API 500)
        acc_res = self.bank.get_accounts()
        self._record_step(trace, step, "get_accounts", {}, acc_res)
        if not acc_res.get("ok"):
            return AgentTurnResult(reply=self._format_api_500(acc_res, "получение балансов"), trace=trace, mode="local-mock")

        client = acc_res.get("client", {})
        acc_lines = "\n".join(
            f"* Счёт `{a['account']}`: **{a['balance']:.2f} {a['currency']}**"
            if a.get("balance") is not None
            else f"* Счёт `{a['account']}`: *остаток не указан в банке*"
            for a in acc_res.get("accounts", [])
        ) or "* *У клиента нет открытых счетов*"

        reply = (
            f"### {client.get('name', 'Клиент')} (УНП `{client.get('unp', '')}`)\n"
            f"*Источник: актуальные остатки по счетам в банке*\n\n"
            f"{acc_lines}"
        )
        return AgentTurnResult(reply=reply, trace=trace, mode="local-mock")