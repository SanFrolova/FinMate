import json
from typing import Any

from api.service import MockBankService

BANK_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_accounts",
            "description": (
                "Возвращает профиль активного клиента (ИП/ЮЛ) и его счета с остатками из balances/clients "
                "и источником данных. Если у клиента открыто 2 и более счетов и счёт не указан пользователем, "
                "обязательно уточни выбор счёта."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_counterparty",
            "description": (
                "Ищет контрагентов в справочнике counterparties по названию или УНП. "
                "Если справочник вернул пустой список [], обязательно вызови search_transactions, чтобы извлечь реквизиты из истории платежей. "
                "Если найдено несколько счетов (дубликаты в справочнике) или пустые реквизиты (accounts: [], bic: null), сообщи пользователю."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Название или УНП контрагента, например 'Альфа', 'Бета', 'Гамма', 'Сигма', 'АСТРА', 'БМЗ'.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_clients_by_chief",
            "description": (
                "Ищет компании и ИП в базе clients по ФИО руководителя (chiefName) или названию организации."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chief_query": {
                        "type": "string",
                        "description": "ФИО руководителя или часть имени, например 'Хмурый Виктор Александрович'.",
                    }
                },
                "required": ["chief_query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_transactions",
            "description": (
                "Ищет платёжные документы в documents/document_statuses (отсортированы от новых к старым). "
                "Возвращает дату, время исполнения, номер документа, системный ID, референс IFT..., счёт списания, "
                "контрагента, УНП, счёт получателя, сумму, назначение платежа (purpose), статус и is_favorite."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "counterparty": {
                        "type": "string",
                        "description": "Фильтр по названию или УНП контрагента.",
                    },
                    "status_name": {
                        "type": "string",
                        "description": "Фильтр по статусу документа ('Исполнен', 'Черновик', 'Принят банком', 'Отклонен').",
                    },
                    "account": {
                        "type": "string",
                        "description": "Номер счёта списания клиента (IBAN).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cashflow_forecast",
            "description": (
                "Рассчитывает финансовый прогноз с двумя сценариями: 1) только избранные/регулярные платежи (isFavorite: true) "
                "и 2) повторение всех расходов периода, с проверкой на кассовый разрыв и перечислением пробелов в данных."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_payment",
            "description": (
                "Проверяет сумму (> 0) и достаточность средств на счёте клиента, создаёт черновик платежа "
                "(Статус: Черновик, ID 17040) со статусом AWAITING_CONFIRMATION. НЕ списывает средства без подтверждения клиента."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "from_account": {"type": "string", "description": "Номер счёта списания клиента (IBAN)."},
                    "recipient_name": {"type": "string", "description": "Наименование контрагента-получателя."},
                    "recipient_unp": {"type": "string", "description": "УНП получателя."},
                    "recipient_account": {"type": "string", "description": "Счёт получателя (IBAN)."},
                    "recipient_bank": {"type": "string", "description": "Банк получателя."},
                    "recipient_bic": {"type": "string", "description": "БИК банка получателя.", "default": "BPSBBY2X"},
                    "purpose": {"type": "string", "description": "Назначение платежа (PAYMENT_PURPOSE)."},
                    "amount": {"type": "number", "description": "Сумма платежа в BYN (строго больше 0)."},
                },
                "required": [
                    "from_account",
                    "recipient_name",
                    "recipient_unp",
                    "recipient_account",
                    "recipient_bank",
                    "purpose",
                    "amount",
                ],
            },
        },
    },
]


class ToolRegistry:
    DISALLOWED_LLM_TOOLS = frozenset({"confirm_payment", "cancel_payment"})

    def __init__(self, bank_service: MockBankService) -> None:
        self._bank = bank_service
        self._handlers = {
            "get_accounts": self._handle_get_accounts,
            "find_counterparty": self._handle_find_counterparty,
            "find_clients_by_chief": self._handle_find_clients_by_chief,
            "search_transactions": self._handle_search_transactions,
            "get_cashflow_forecast": self._handle_get_cashflow_forecast,
            "prepare_payment": self._handle_prepare_payment,
        }

    @staticmethod
    def _validation_error(message: str, error_code: str = "VALIDATION_ERROR") -> dict[str, Any]:
        return {"ok": False, "error": error_code, "message": message}

    def _handle_get_accounts(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._bank.get_accounts()

    def _handle_find_counterparty(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return self._validation_error("Не указан параметр 'query' для поиска контрагента.")
        return self._bank.find_counterparty(query=query)

    def _handle_find_clients_by_chief(self, args: dict[str, Any]) -> dict[str, Any]:
        chief_query = str(args.get("chief_query") or "").strip()
        if not chief_query:
            return self._validation_error("Не указан параметр 'chief_query' (ФИО руководителя или название).")
        return self._bank.find_clients_by_chief(chief_query=chief_query)

    def _handle_search_transactions(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._bank.search_transactions(
            counterparty=args.get("counterparty") or None,
            status_name=args.get("status_name") or None,
            account=args.get("account") or None,
        )

    def _handle_get_cashflow_forecast(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._bank.get_cashflow_forecast()

    def _handle_prepare_payment(self, args: dict[str, Any]) -> dict[str, Any]:
        from_account = str(args.get("from_account") or "").strip()
        recipient_name = str(args.get("recipient_name") or "").strip()
        recipient_unp = str(args.get("recipient_unp") or "").strip()
        recipient_account = str(args.get("recipient_account") or "").strip()
        recipient_bank = str(args.get("recipient_bank") or "").strip()
        recipient_bic = str(args.get("recipient_bic") or "").strip()
        purpose = str(args.get("purpose") or "").strip()
        raw_amount = args.get("amount")

        try:
            amount = float(raw_amount)
        except (TypeError, ValueError):
            return self._validation_error("Сумма платежа ('amount') должна быть числом больше нуля.")

        if amount <= 0:
            return self._validation_error(
                f"Ошибка валидации: сумма платежа должна быть строго больше нуля (указано {amount})."
            )

        # Автоподстановка счёта списания из БД, если LLM не передала from_account
        if not from_account:
            acc_res = self._bank.get_accounts()
            if not acc_res.get("ok"):
                return acc_res
            valid_accs = [a for a in acc_res.get("accounts", []) if a.get("balance") is not None]
            if len(valid_accs) == 1:
                from_account = valid_accs[0]["account"]
            elif len(valid_accs) > 1:
                accs_desc = ", ".join(f"{a['account']} ({a['balance']:.2f} {a['currency']})" for a in valid_accs)
                return self._validation_error(
                    f"У клиента открыто несколько счетов ({accs_desc}). Уточните у пользователя, с какого счёта списать {amount:.2f} BYN."
                )

        # Автоподстановка реквизитов получателя из справочника (или истории), если LLM не передала их
        if recipient_name and (not recipient_account or not recipient_bank or not recipient_unp):
            cp_res = self._bank.find_counterparty(query=recipient_name)
            if not cp_res.get("ok"):
                return cp_res
            cps = cp_res.get("counterparties", [])
            if len(cps) == 1:
                cp = cps[0]
                recipient_name = cp.get("name") or recipient_name
                recipient_unp = recipient_unp or cp.get("unp", "")
                recipient_account = recipient_account or cp.get("account", "")
                recipient_bank = recipient_bank or cp.get("bank", "")
                recipient_bic = recipient_bic or cp.get("bic", "")
            elif len(cps) > 1:
                unique_accs = list(dict.fromkeys(c.get("account") for c in cps if c.get("account")))
                if len(unique_accs) > 1:
                    return self._validation_error(
                        f"У контрагента {cps[0]['name']} в справочнике найдено несколько счетов: {', '.join(unique_accs)}. Уточните счёт получателя."
                    )
                cp = cps[0]
                recipient_name = cp.get("name") or recipient_name
                recipient_unp = recipient_unp or cp.get("unp", "")
                recipient_account = recipient_account or cp.get("account", "")
                recipient_bank = recipient_bank or cp.get("bank", "")
                recipient_bic = recipient_bic or cp.get("bic", "")
            else:
                # Fallback на историю операций (кейс ООО Сигма)
                tx_res = self._bank.search_transactions(counterparty=recipient_name)
                docs = tx_res.get("documents", []) if tx_res.get("ok") else []
                if docs:
                    latest = docs[0]
                    recipient_name = latest.get("counterparty_name") or recipient_name
                    recipient_unp = recipient_unp or latest.get("counterparty_unp", "")
                    recipient_account = recipient_account or latest.get("counterparty_account", "")
                    recipient_bank = recipient_bank or latest.get("counterparty_bank", "")
                    recipient_bic = recipient_bic or latest.get("counterparty_bic", "")

        recipient_bic = recipient_bic or "BPSBBY2X"

        missing = []
        if not from_account:
            missing.append("счёт списания (from_account)")
        if not recipient_name:
            missing.append("наименование получателя (recipient_name)")
        if not recipient_account:
            missing.append("расчётный счёт получателя (recipient_account)")
        if not recipient_bank:
            missing.append("банк получателя (recipient_bank)")
        if not purpose:
            missing.append("назначение платежа (purpose)")

        if missing:
            return self._validation_error(
                "Не хватает обязательных реквизитов для создания черновика: " + ", ".join(missing) + "."
            )

        return self._bank.prepare_payment(
            from_account=from_account,
            recipient_name=recipient_name,
            recipient_unp=recipient_unp,
            recipient_account=recipient_account,
            recipient_bank=recipient_bank,
            recipient_bic=recipient_bic,
            purpose=purpose,
            amount=amount,
        )

    def execute(self, tool_name: str, raw_arguments: str) -> tuple[dict[str, Any], str]:
        if tool_name in self.DISALLOWED_LLM_TOOLS:
            result = self._validation_error(
                f"Инструмент '{tool_name}' запрещён для прямого вызова моделью: требуется явное подтверждение пользователя.",
                error_code="TOOL_NOT_ALLOWED_FOR_LLM",
            )
            return result, json.dumps(result, ensure_ascii=False)

        handler = self._handlers.get(tool_name)
        if handler is None:
            result = {"ok": False, "error": "UNKNOWN_TOOL", "message": f"Неизвестный инструмент: {tool_name}"}
            return result, json.dumps(result, ensure_ascii=False)

        try:
            args = json.loads(raw_arguments) if raw_arguments else {}
            if not isinstance(args, dict):
                result = self._validation_error("Аргументы инструмента должны быть JSON-объектом.")
            else:
                result = handler(args)
        except Exception as exc:
            result = {"ok": False, "error": "TOOL_EXECUTION_ERROR", "message": str(exc)}

        return result, json.dumps(result, ensure_ascii=False)