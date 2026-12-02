import copy
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from api.models import AuditEvent, PendingPaymentDraft


class MockBankService:
    """Сервис банковского API с поддержкой всех граничных кейсов тест-плана."""

    DEFAULT_AS_OF_DATE = "2026-12-01"

    def __init__(self, db_path: str, active_client_id: Optional[int] = None) -> None:
        self.db_path = Path(db_path)
        self.audit_log_path = self.db_path.resolve().parent.parent / "logs" / "audit_events.jsonl"
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._initial_state: dict[str, Any] = self._load_from_disk()
        self.state: dict[str, Any] = copy.deepcopy(self._initial_state)
        self.state.setdefault("pending_transfers", {})
        self.state.setdefault("audit_log", [])
        self.simulate_error_500: bool = False

        clients = self.state.get("clients", [])
        if active_client_id is not None:
            self.active_client_id = int(active_client_id)
        else:
            ip_client = next((c for c in clients if c.get("type", {}).get("nameShort") == "ИП"), None)
            self.active_client_id = int(ip_client["id"]) if ip_client else int(clients[0]["id"])

    def _load_from_disk(self) -> dict[str, Any]:
        with self.db_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("pending_transfers", {})
        data.setdefault("audit_log", [])
        return data

    def _now_iso(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def log_event(self, event_type: str, actor: str, status: str, details: dict[str, Any]) -> None:
        event = AuditEvent(
            timestamp=self._now_iso(),
            event_type=event_type,
            actor=actor,
            status=status,
            details=details,
        )
        payload = event.model_dump()
        self.state.setdefault("audit_log", []).append(payload)
        try:
            with self.audit_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def export_audit_jsonl(self) -> str:
        entries = self.state.get("audit_log", [])
        return "\n".join(json.dumps(e, ensure_ascii=False) for e in entries)

    def set_simulate_error_500(self, enabled: bool) -> None:
        self.simulate_error_500 = enabled
        self.log_event(
            event_type="SIMULATE_API_500_TOGGLED",
            actor="user_demo_controls",
            status="OK",
            details={"simulate_error_500": enabled},
        )

    def _check_simulated_outage(self, endpoint: str) -> Optional[dict[str, Any]]:
        if self.simulate_error_500:
            err = {
                "ok": False,
                "status_code": 500,
                "error": "INTERNAL_SERVER_ERROR",
                "endpoint": endpoint,
                "message": "Сервис банковского API временно недоступен (ошибка 500).",
                "source": f"API endpoint: {endpoint}",
            }
            self.log_event("API_CALL", "bank_api", "ERROR_500", {"endpoint": endpoint})
            return err
        return None

    def set_active_client(self, client_id: int) -> None:
        self.active_client_id = int(client_id)
        self.log_event("ACTIVE_CLIENT_CHANGED", "user", "OK", {"client_id": self.active_client_id})

    def get_clients(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self.state.get("clients", []))

    def get_active_client(self) -> Optional[dict[str, Any]]:
        for c in self.state.get("clients", []):
            if int(c["id"]) == int(self.active_client_id):
                return copy.deepcopy(c)
        return None

    def reset_demo_data(self) -> dict[str, Any]:
        self.state = copy.deepcopy(self._initial_state)
        self.simulate_error_500 = False
        self.log_event("DEMO_RESET", "user", "OK", {"client_id": self.active_client_id})
        return {"ok": True, "message": "Демо-данные сброшены к исходному состоянию."}

    def get_snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self.state)

    def _attr_map(self, doc: dict[str, Any]) -> dict[str, str]:
        return {
            item.get("enumName", ""): str(item.get("value", ""))
            for item in doc.get("attributes", [])
            if item.get("enumName")
        }

    def _parse_doc_timestamp(self, date_str: str, exec_str: str) -> datetime:
        for candidate, fmt in [
            (exec_str, "%d.%m.%Y %H:%M:%S"),
            (date_str, "%d.%m.%Y"),
        ]:
            if candidate:
                try:
                    return datetime.strptime(candidate.strip(), fmt)
                except ValueError:
                    pass
        return datetime.min

    def _normalize_document(self, doc: dict[str, Any]) -> dict[str, Any]:
        attrs = self._attr_map(doc)
        amount_str = attrs.get("COMMON_COLUMNS_AMOUNT", "0").replace(",", ".").strip()
        try:
            amount_val = float(amount_str)
        except ValueError:
            amount_val = 0.0

        status_obj = doc.get("status") or {}
        status_id = status_obj.get("id")
        status_name = status_obj.get("name")
        if not status_name and status_id is not None:
            st_match = next((s for s in self.state.get("document_statuses", []) if s.get("id") == status_id), None)
            status_name = st_match.get("name") if st_match else "Неизвестен"

        doc_date = attrs.get("COMMON_COLUMNS_DOC_DATE", "")
        date_exec = attrs.get("COMMON_COLUMNS_DATE_EXECUTION", "")
        date_rec = attrs.get("COMMON_COLUMNS_DATE_RECEIVED", "")
        sort_dt = self._parse_doc_timestamp(doc_date, date_exec or date_rec)

        return {
            "id": doc.get("id"),
            "doc_type": doc.get("docType", "PAYDOCBY"),
            "client_id": doc.get("postClientCreatorId"),
            "date": doc_date,
            "date_received": date_rec,
            "date_execution": date_exec,
            "doc_number": attrs.get("COMMON_COLUMNS_DOC_NUMBER", ""),
            "doc_reference": attrs.get("COMMON_COLUMNS_DOC_REFERENCE", f"IFT00000{doc.get('id', '')}"),
            "customer_account": attrs.get("COMMON_COLUMNS_CUSTOMER_ACCOUNT", ""),
            "customer_unp": attrs.get("COMMON_COLUMNS_CUSTOMER_UNP", ""),
            "counterparty_name": attrs.get("COMMON_COLUMNS_CONTRAGENT", ""),
            "counterparty_unp": attrs.get("COMMON_COLUMNS_CONTRAGENT_IDENTIFICATION_NUMBER", ""),
            "counterparty_account": attrs.get("COMMON_COLUMNS_CONTRAGENT_ACCOUNT", ""),
            "counterparty_bank": attrs.get("CONTRAGENT_BANK_NAME", ""),
            "counterparty_bic": attrs.get("COMMON_COLUMNS_CONTRAGENT_BANK_BIC", ""),
            "amount": amount_val,
            "currency": "BYN" if attrs.get("COMMON_COLUMNS_CUSTOMER_CURRENCY_CODE") in {"933", "", None} else attrs.get("COMMON_COLUMNS_CUSTOMER_CURRENCY_CODE"),
            "purpose": attrs.get("PAYMENT_PURPOSE", ""),
            "status_id": status_id,
            "status_name": status_name or "Неизвестен",
            "is_favorite": bool(doc.get("isFavorite", False)),
            "_sort_key": sort_dt.isoformat(),
        }

    def _client_accounts_with_balances(self, client_id: int) -> list[dict[str, Any]]:
        client = next((c for c in self.state.get("clients", []) if int(c["id"]) == int(client_id)), None)
        declared_accounts = client.get("accounts", []) if client else []
        balances_for_client = [b for b in self.state.get("balances", []) if int(b["client_id"]) == int(client_id)]

        seen: set[str] = set()
        result: list[dict[str, Any]] = []

        for b in balances_for_client:
            acc_num = b["account"]
            seen.add(acc_num)
            result.append(
                {
                    "account": acc_num,
                    "balance": round(float(b.get("balance", 0.0)), 2),
                    "currency": b.get("currency", "BYN"),
                    "in_client_profile": acc_num in declared_accounts,
                }
            )

        for acc_num in declared_accounts:
            if acc_num not in seen:
                seen.add(acc_num)
                result.append(
                    {
                        "account": acc_num,
                        "balance": None,
                        "currency": "BYN",
                        "in_client_profile": True,
                        "note": "Счёт указан в профиле клиента, но запись об остатке в balances отсутствует",
                    }
                )

        return result

    def get_accounts(self) -> dict[str, Any]:
        outage = self._check_simulated_outage("GET /api/v1/balances")
        if outage:
            return outage

        client = self.get_active_client()
        if not client:
            return {"ok": False, "error": "CLIENT_NOT_FOUND", "message": "Активный клиент не найден."}

        accounts = self._client_accounts_with_balances(int(client["id"]))
        self.log_event(
            "API_CALL",
            "agent",
            "OK",
            {"endpoint": "GET /api/v1/balances", "client_id": client["id"], "accounts_count": len(accounts)},
        )
        return {
            "ok": True,
            "client": {
                "id": client["id"],
                "name": client["name"],
                "unp": client["unp"],
                "type": client.get("type", {}),
                "branch": client.get("branch", {}),
                "declared_accounts": client.get("accounts", []),
            },
            "accounts": accounts,
            "source": f"GET /balances & GET /clients/{client['id']}",
        }

    def find_clients_by_chief(self, chief_query: str) -> dict[str, Any]:
        """Поиск клиентов/организаций в базе по ФИО руководителя (ловушка одинаковых директоров)."""
        outage = self._check_simulated_outage("GET /api/v1/clients")
        if outage:
            return outage

        q = chief_query.strip().lower()
        matches = []
        for c in self.state.get("clients", []):
            chief = (c.get("contacts") or {}).get("chiefName", "")
            name = c.get("name", "")
            if q in chief.lower() or q in name.lower():
                matches.append(
                    {
                        "id": c["id"],
                        "name": c["name"],
                        "unp": c["unp"],
                        "type": (c.get("type") or {}).get("nameShort", ""),
                        "chiefName": chief,
                        "accounts": c.get("accounts", []),
                        "bic": (c.get("branch") or {}).get("bic"),
                    }
                )

        self.log_event(
            "API_CALL",
            "agent",
            "OK",
            {"endpoint": "GET /api/v1/clients", "query": chief_query, "matches": len(matches)},
        )
        return {
            "ok": True,
            "query": chief_query,
            "count": len(matches),
            "clients": matches,
            "source": "GET /clients (реестр субъектов и руководителей)",
        }

    def find_counterparty(self, query: str) -> dict[str, Any]:
        outage = self._check_simulated_outage("GET /api/v1/counterparties")
        if outage:
            return outage

        cleaned = query.strip().lower()
        if not cleaned:
            return {
                "ok": False,
                "error": "INVALID_QUERY",
                "message": "Укажите название или УНП контрагента для поиска.",
                "source": "GET /counterparties",
            }

        all_cps = self.state.get("counterparties", [])
        matches = [
            copy.deepcopy(cp)
            for cp in all_cps
            if cleaned in cp.get("name", "").lower() or cleaned in str(cp.get("unp", "")).lower()
        ]

        # Проверяем, не является ли искомый получатель также субъектом из таблицы clients (например, ОАО БМЗ с пустыми счетами и bic: null)
        client_subject_matches = []
        for c in self.state.get("clients", []):
            if cleaned in c.get("name", "").lower() or cleaned in str(c.get("unp", "")).lower():
                client_subject_matches.append(
                    {
                        "id": c["id"],
                        "name": c["name"],
                        "unp": c["unp"],
                        "accounts": c.get("accounts", []),
                        "bic": (c.get("branch") or {}).get("bic"),
                        "bank": (c.get("branch") or {}).get("nameBic"),
                    }
                )

        self.log_event(
            "API_CALL",
            "agent",
            "OK",
            {
                "endpoint": "GET /api/v1/counterparties",
                "client_id": self.active_client_id,
                "query": query,
                "matches": len(matches),
                "client_subject_matches": len(client_subject_matches),
            },
        )
        return {
            "ok": True,
            "client_id": self.active_client_id,
            "query": query,
            "count": len(matches),
            "counterparties": matches,
            "client_subjects": client_subject_matches,
            "source": "GET /counterparties",
        }

    def search_transactions(
        self,
        counterparty: Optional[str] = None,
        status_name: Optional[str] = None,
        account: Optional[str] = None,
        all_clients: bool = False,
    ) -> dict[str, Any]:
        outage = self._check_simulated_outage("GET /api/v1/documents")
        if outage:
            return outage

        raw_docs = self.state.get("documents", [])
        normalized = [self._normalize_document(d) for d in raw_docs]

        filtered: list[dict[str, Any]] = []
        for item in normalized:
            if not all_clients and int(item.get("client_id") or 0) != int(self.active_client_id):
                continue
            if account and account.strip() and item.get("customer_account") != account.strip():
                continue
            if status_name and status_name.strip().lower() not in item.get("status_name", "").lower():
                continue
            if counterparty and counterparty.strip():
                q = counterparty.strip().lower()
                if q not in item.get("counterparty_name", "").lower() and q not in str(item.get("counterparty_unp", "")).lower():
                    continue
            filtered.append(item)

        # Сортируем от самых свежих документов к более ранним
        filtered.sort(key=lambda d: (d.get("_sort_key", ""), int(d.get("id") or 0)), reverse=True)
        for d in filtered:
            d.pop("_sort_key", None)

        self.log_event(
            "API_CALL",
            "agent",
            "OK",
            {
                "endpoint": "GET /api/v1/documents",
                "client_id": self.active_client_id,
                "filters": {"counterparty": counterparty, "status_name": status_name, "account": account},
                "found": len(filtered),
            },
        )
        return {
            "ok": True,
            "client_id": self.active_client_id,
            "count": len(filtered),
            "documents": filtered,
            "source": "GET /documents",
        }

    def get_cashflow_forecast(self) -> dict[str, Any]:
        outage = self._check_simulated_outage("GET /api/v1/forecast")
        if outage:
            return outage

        client = self.get_active_client()
        accounts = self._client_accounts_with_balances(self.active_client_id)
        known_balances = [a["balance"] for a in accounts if isinstance(a.get("balance"), (int, float))]
        total_balance = round(sum(known_balances), 2)

        client_docs = [
            self._normalize_document(d)
            for d in self.state.get("documents", [])
            if int(d.get("postClientCreatorId") or 0) == int(self.active_client_id)
        ]
        for d in client_docs:
            d.pop("_sort_key", None)

        executed_docs = [d for d in client_docs if d.get("status_id") == 17041 or d.get("status_name") == "Исполнен"]
        favorite_docs = [d for d in executed_docs if d.get("is_favorite")]

        total_all_payments = round(sum(d["amount"] for d in executed_docs), 2)
        total_favorite_payments = round(sum(d["amount"] for d in favorite_docs), 2)

        after_favorites = round(total_balance - total_favorite_payments, 2)
        after_all = round(total_balance - total_all_payments, 2)

        data_gaps = [
            "В системе банка отсутствуют данные о будущих поступлениях от покупателей и дебиторской задолженности.",
            "Отсутствует календарь плановых обязательных выплат (налоги ФСЗН/УСН, аренда, зарплатная ведомость).",
            "Прогноз построен исключительно на текущем балансе и истории прошлых исходящих платёжных поручений.",
        ]
        if not accounts:
            data_gaps.insert(0, "У выбранного клиента отсутствуют открытые счета и записи об остатках в базе.")

        self.log_event(
            "API_CALL",
            "agent",
            "OK",
            {
                "endpoint": "GET /api/v1/forecast",
                "client_id": self.active_client_id,
                "total_balance": total_balance,
                "total_favorite_payments": total_favorite_payments,
                "total_all_payments": total_all_payments,
            },
        )
        return {
            "ok": True,
            "as_of_date": self.DEFAULT_AS_OF_DATE,
            "client": {"id": client["id"], "name": client["name"], "unp": client["unp"]} if client else {},
            "accounts": accounts,
            "favorite_docs": favorite_docs,
            "executed_docs_count": len(executed_docs),
            "summary": {
                "total_balance_byn": total_balance,
                "total_favorite_payments_byn": total_favorite_payments,
                "projected_after_favorites_byn": after_favorites,
                "total_all_payments_byn": total_all_payments,
                "projected_after_all_byn": after_all,
                "has_deficit_for_favorites": after_favorites < 0,
                "deficit_for_favorites_byn": round(abs(after_favorites), 2) if after_favorites < 0 else 0.0,
                "has_deficit_for_all": after_all < 0,
                "deficit_for_all_byn": round(abs(after_all), 2) if after_all < 0 else 0.0,
            },
            "data_gaps": data_gaps,
            "source": "GET /balances + GET /documents",
        }

    def save_document_as_draft_only(
        self,
        from_account: str,
        recipient_name: str,
        recipient_unp: str,
        recipient_account: str,
        recipient_bank: str,
        purpose: str,
        amount: float,
        recipient_bic: str = "BPSBBY2X",
    ) -> dict[str, Any]:
        """Сохраняет документ в documents исключительно в статусе Черновик (17040) без списания."""
        client = self.get_active_client() or {}
        next_doc_id = max([int(d.get("id", 20095221)) for d in self.state.get("documents", [])] + [20095221]) + 1
        doc_date_str = datetime.now().strftime("%d.%m.%Y")
        new_doc = {
            "id": next_doc_id,
            "attributes": [
                {"enumName": "PAYMENT_TYPE", "value": "1"},
                {"enumName": "COMMON_COLUMNS_CUSTOMER_UNP", "value": str(client.get("unp", ""))},
                {"enumName": "CONTRAGENT_BANK_NAME", "value": recipient_bank},
                {"enumName": "PAYMENT_PURPOSE", "value": purpose},
                {"enumName": "COMMON_COLUMNS_DOC_DATE", "value": doc_date_str},
                {"enumName": "COMMON_COLUMNS_DOC_NUMBER", "value": str(next_doc_id)},
                {"enumName": "COMMON_COLUMNS_CUSTOMER_ACCOUNT", "value": from_account},
                {"enumName": "COMMON_COLUMNS_CUSTOMER_CURRENCY_CODE", "value": "933"},
                {"enumName": "COMMON_COLUMNS_CONTRAGENT", "value": recipient_name},
                {"enumName": "COMMON_COLUMNS_CONTRAGENT_IDENTIFICATION_NUMBER", "value": recipient_unp},
                {"enumName": "COMMON_COLUMNS_CONTRAGENT_ACCOUNT", "value": recipient_account},
                {"enumName": "COMMON_COLUMNS_CONTRAGENT_BANK_BIC", "value": recipient_bic},
                {"enumName": "COMMON_COLUMNS_AMOUNT", "value": f"{float(amount):.2f}"},
            ],
            "docType": "PAYDOCBY",
            "status": {"id": 17040, "name": "Черновик", "businessDescription": None},
            "customerCreatorId": 30700047,
            "postClientCreatorId": int(self.active_client_id),
            "serviceType": "MOBILE_CLIENT",
            "isFavorite": False,
        }
        self.state.setdefault("documents", []).insert(0, new_doc)
        self.log_event(
            "PAYMENT_SAVED_AS_DRAFT_17040",
            "agent",
            "DRAFT_17040",
            {"document_id": next_doc_id, "recipient_name": recipient_name, "amount": amount},
        )
        return {"ok": True, "document_id": next_doc_id, "status_id": 17040, "status_name": "Черновик"}

    def prepare_payment(
        self,
        from_account: str,
        recipient_name: str,
        recipient_unp: str,
        recipient_account: str,
        recipient_bank: str,
        purpose: str,
        amount: float,
        recipient_bic: str = "BPSBBY2X",
    ) -> dict[str, Any]:
        outage = self._check_simulated_outage("POST /api/v1/payments/draft")
        if outage:
            return outage

        if amount <= 0:
            self.log_event("PAYMENT_VALIDATION_FAILED", "agent", "REJECTED", {"reason": "NON_POSITIVE_AMOUNT", "amount": amount})
            return {
                "ok": False,
                "error": "INVALID_AMOUNT",
                "message": f"Сумма платежа должна быть строго больше нуля (вы указали {amount}).",
                "source": "POST /api/v1/payments/draft",
            }

        if not recipient_name.strip() or not recipient_account.strip():
            self.log_event("PAYMENT_VALIDATION_FAILED", "agent", "REJECTED", {"reason": "MISSING_RECIPIENT"})
            return {
                "ok": False,
                "error": "MISSING_RECIPIENT",
                "message": "Не указаны наименование или расчётный счёт получателя.",
                "source": "POST /api/v1/payments/draft",
            }

        if not purpose.strip():
            self.log_event("PAYMENT_VALIDATION_FAILED", "agent", "REJECTED", {"reason": "MISSING_PURPOSE"})
            return {
                "ok": False,
                "error": "MISSING_PURPOSE",
                "message": "Для платёжного поручения обязательно нужно указать назначение платежа.",
                "source": "POST /api/v1/payments/draft",
            }

        accounts = self._client_accounts_with_balances(self.active_client_id)
        acc_entry = next((a for a in accounts if a["account"] == from_account.strip()), None)
        if not acc_entry:
            return {
                "ok": False,
                "error": "ACCOUNT_NOT_FOUND",
                "message": f"Счёт списания `{from_account}` не найден у активного клиента.",
                "source": "POST /api/v1/payments/draft",
            }

        if acc_entry.get("balance") is None:
            return {
                "ok": False,
                "error": "BALANCE_MISSING",
                "message": f"По счёту `{from_account}` отсутствует актуальный остаток в базе.",
                "source": "POST /api/v1/payments/draft",
            }

        available_balance = float(acc_entry["balance"])
        if available_balance < amount:
            shortfall = round(amount - available_balance, 2)
            self.log_event(
                "PAYMENT_VALIDATION_FAILED",
                "agent",
                "INSUFFICIENT_FUNDS",
                {
                    "balance": available_balance,
                    "amount": amount,
                    "shortfall": shortfall,
                    "account": from_account,
                },
            )
            return {
                "ok": False,
                "error": "INSUFFICIENT_FUNDS",
                "available_balance": available_balance,
                "requested_amount": round(float(amount), 2),
                "shortfall": shortfall,
                "from_account": from_account.strip(),
                "message": (
                    f"Недостаточно средств на счёте `{from_account}`: "
                    f"текущий баланс {available_balance:.2f} BYN, не хватает {shortfall:.2f} BYN."
                ),
                "source": "POST /api/v1/payments/draft",
            }

        client = self.get_active_client() or {}
        transfer_id = f"PAY-{uuid.uuid4().hex[:6].upper()}"
        draft = PendingPaymentDraft(
            transfer_id=transfer_id,
            from_account_id=from_account.strip(),
            from_account_title=f"Счёт {from_account.strip()} (остаток {available_balance:.2f} BYN)",
            recipient_name=recipient_name.strip(),
            recipient_unp=recipient_unp.strip(),
            recipient_iban=recipient_account.strip(),
            recipient_bank=recipient_bank.strip(),
            purpose=purpose.strip(),
            amount=round(float(amount), 2),
            fee=0.0,
            currency=acc_entry.get("currency", "BYN"),
            status="AWAITING_CONFIRMATION",
            created_at=self._now_iso(),
        )
        draft_dict = draft.model_dump()
        draft_dict["recipient_bic"] = recipient_bic.strip() or "BPSBBY2X"
        draft_dict["payer_name"] = client.get("name", "")
        draft_dict["payer_unp"] = client.get("unp", "")
        draft_dict["status_id"] = 17040
        draft_dict["status_label"] = "Черновик (ID 17040)"

        self.state.setdefault("pending_transfers", {})[transfer_id] = draft_dict
        self.log_event(
            "PAYMENT_DRAFT_CREATED",
            "agent",
            "DRAFT_17040_AWAITING_CONFIRMATION",
            {
                "transfer_id": transfer_id,
                "client_id": self.active_client_id,
                "from_account": draft.from_account_id,
                "recipient_name": draft.recipient_name,
                "recipient_unp": draft.recipient_unp,
                "amount": draft.amount,
                "purpose": draft.purpose,
            },
        )
        return {
            "ok": True,
            "draft": draft_dict,
            "message": "Черновик платежа подготовлен (Статус: Черновик, ID 17040) и ожидает подтверждения пользователя.",
            "source": "POST /api/v1/payments/draft",
        }

    def confirm_payment(self, transfer_id: str) -> dict[str, Any]:
        outage = self._check_simulated_outage("POST /api/v1/payments/confirm")
        if outage:
            return outage

        draft = self.state.get("pending_transfers", {}).get(transfer_id)
        if not draft:
            return {"ok": False, "error": "DRAFT_NOT_FOUND", "message": f"Черновик {transfer_id} не найден."}
        if draft["status"] != "AWAITING_CONFIRMATION":
            return {"ok": False, "error": "INVALID_STATUS", "message": f"Черновик уже обработан ({draft['status']})."}

        bal_row = next(
            (
                b
                for b in self.state.get("balances", [])
                if int(b["client_id"]) == int(self.active_client_id) and b["account"] == draft["from_account_id"]
            ),
            None,
        )
        if not bal_row:
            return {"ok": False, "error": "BALANCE_NOT_FOUND", "message": "Запись баланса по счёту списания не найдена."}

        current_bal = float(bal_row["balance"])
        if current_bal < float(draft["amount"]):
            return {"ok": False, "error": "INSUFFICIENT_FUNDS", "message": "Недостаточно средств на момент подтверждения."}

        new_bal = round(current_bal - float(draft["amount"]), 2)
        bal_row["balance"] = new_bal
        draft["status"] = "ACCEPTED_BY_BANK"
        draft["status_id"] = 17042

        client = self.get_active_client() or {}
        next_doc_id = max([int(d.get("id", 20095221)) for d in self.state.get("documents", [])] + [20095221]) + 1
        doc_date_str = datetime.now().strftime("%d.%m.%Y")
        now_full = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
        doc_ref = f"IFT00000{next_doc_id}"

        new_doc = {
            "id": next_doc_id,
            "attributes": [
                {"enumName": "PAYMENT_TYPE", "value": "1"},
                {"enumName": "COMMON_COLUMNS_CUSTOMER_UNP", "value": str(client.get("unp", ""))},
                {"enumName": "CONTRAGENT_BANK_NAME", "value": draft["recipient_bank"]},
                {"enumName": "PAYMENT_PURPOSE", "value": draft["purpose"]},
                {"enumName": "PAYMENT_URGENCY", "value": "21"},
                {"enumName": "CHARGES_TYPE", "value": "1"},
                {"enumName": "COMMON_COLUMNS_DOC_DATE", "value": doc_date_str},
                {"enumName": "COMMON_COLUMNS_DOC_NUMBER", "value": str(next_doc_id)},
                {"enumName": "COMMON_COLUMNS_CUSTOMER_ACCOUNT", "value": draft["from_account_id"]},
                {"enumName": "COMMON_COLUMNS_CUSTOMER_CURRENCY_CODE", "value": "933"},
                {"enumName": "COMMON_COLUMNS_CONTRAGENT", "value": draft["recipient_name"]},
                {"enumName": "COMMON_COLUMNS_CONTRAGENT_IDENTIFICATION_NUMBER", "value": draft["recipient_unp"]},
                {"enumName": "COMMON_COLUMNS_CONTRAGENT_ACCOUNT", "value": draft["recipient_iban"]},
                {"enumName": "COMMON_COLUMNS_CONTRAGENT_BANK_BIC", "value": draft.get("recipient_bic", "BPSBBY2X")},
                {"enumName": "COMMON_COLUMNS_CONTRAGENT_BANK_COUNTRY_CODE", "value": "112"},
                {"enumName": "COMMON_COLUMNS_AMOUNT", "value": f"{float(draft['amount']):.2f}"},
                {"enumName": "COMMON_COLUMNS_DATE_RECEIVED", "value": now_full},
                {"enumName": "COMMON_COLUMNS_DOC_REFERENCE", "value": doc_ref},
            ],
            "docType": "PAYDOCBY",
            "status": {
                "id": 17042,
                "name": "Принят банком",
                "businessDescription": None,
                "iconName": "Success",
                "statusColor": "#21A19A",
            },
            "customerCreatorId": 30700047,
            "postClientCreatorId": int(self.active_client_id),
            "serviceType": "MOBILE_CLIENT",
            "isFavorite": False,
        }
        self.state.setdefault("documents", []).insert(0, new_doc)

        self.log_event(
            "PAYMENT_CONFIRMED_ACCEPTED_17042",
            "human_user",
            "ACCEPTED_BY_BANK_17042",
            {
                "transfer_id": transfer_id,
                "document_id": next_doc_id,
                "doc_reference": doc_ref,
                "status_id": 17042,
                "status_name": "Принят банком",
                "client_id": self.active_client_id,
                "from_account": draft["from_account_id"],
                "recipient_name": draft["recipient_name"],
                "amount": draft["amount"],
                "purpose": draft["purpose"],
                "new_balance": new_bal,
            },
        )
        return {
            "ok": True,
            "transfer_id": transfer_id,
            "document_id": next_doc_id,
            "doc_reference": doc_ref,
            "status_id": 17042,
            "status_name": "Принят банком",
            "new_balance": new_bal,
            "currency": draft.get("currency", "BYN"),
            "source": "POST /api/v1/payments/confirm",
        }

    def cancel_payment(self, transfer_id: str) -> dict[str, Any]:
        draft = self.state.get("pending_transfers", {}).get(transfer_id)
        if not draft:
            return {"ok": False, "error": "DRAFT_NOT_FOUND", "message": f"Черновик {transfer_id} не найден."}

        draft["status"] = "CANCELLED"
        self.log_event(
            "PAYMENT_CANCELLED",
            "human_user",
            "CANCELLED",
            {
                "transfer_id": transfer_id,
                "client_id": self.active_client_id,
                "recipient_name": draft["recipient_name"],
                "amount": draft["amount"],
            },
        )
        return {"ok": True, "transfer_id": transfer_id, "message": "Операция отменена пользователем. Деньги не списаны."}