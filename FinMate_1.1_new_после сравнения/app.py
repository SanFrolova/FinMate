import json
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agent.core import (
    PRIVACY_MODE_INTENT_ROUTER,
    PRIVACY_MODE_PII_MASKING,
    BankAgent,
)
from api.service import MockBankService

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "mock_db.json"

load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="FinMate — AI-агент бизнес-банка ИП",
    page_icon="🏦",
    layout="wide",
)

PRIVACY_LABELS = {
    PRIVACY_MODE_INTENT_ROUTER: "🔒 Zero-PII Intent Router (ИИ не видит БД и балансы)",
    PRIVACY_MODE_PII_MASKING: "🎭 PII-Маскирование (ИИ видит только [SUM_1] / [IBAN_1])",
}


def build_welcome_message(client: dict, privacy_mode: str, model_name: str) -> str:
    mode_desc = (
        f"🔒 **Zero-PII Intent Router** (`{model_name}` — ИИ не видит балансы, IBAN и УНП)"
        if privacy_mode == PRIVACY_MODE_INTENT_ROUTER
        else f"🎭 **PII-Маскирование** (`{model_name}` — все суммы и реквизиты скрыты токенами)"
    )
    return (
        f"Здравствуйте! Активный клиент: **{client.get('name', 'ИП')}** (УНП `{client.get('unp', '')}`).\n\n"
        f"Активный режим агента: {mode_desc}.\n\n"
        "Готов к работе с балансами, поиском документов, подготовкой платежей с подтверждением "
        "(кнопкой в UI или словами «Да» / «Нет»), финансовым прогнозом и разбором граничных случаев."
    )


def init_state() -> None:
    if "bank_service" not in st.session_state:
        st.session_state.bank_service = MockBankService(str(DB_PATH))
    if "agent" not in st.session_state:
        st.session_state.agent = BankAgent(bank_service=st.session_state.bank_service)
    if "messages" not in st.session_state:
        client = st.session_state.bank_service.get_active_client() or {}
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": build_welcome_message(
                    client,
                    st.session_state.agent.privacy_mode,
                    st.session_state.agent.model,
                ),
                "trace": [],
                "is_welcome": True,
                "requires_confirmation": False,
            }
        ]
    if "pending_draft" not in st.session_state:
        st.session_state.pending_draft = None


def sync_welcome_message(reset_chat: bool = False) -> None:
    """Адаптирует приветственное сообщение при смене активного клиента или режима агента."""
    client = st.session_state.bank_service.get_active_client() or {}
    welcome_text = build_welcome_message(
        client,
        st.session_state.agent.privacy_mode,
        st.session_state.agent.model,
    )
    welcome_msg = {
        "role": "assistant",
        "content": welcome_text,
        "trace": [],
        "is_welcome": True,
        "requires_confirmation": False,
    }
    if reset_chat or not st.session_state.messages:
        st.session_state.messages = [welcome_msg]
    elif st.session_state.messages[0].get("is_welcome"):
        st.session_state.messages[0]["content"] = welcome_text


def render_quick_reply_actions() -> None:
    """Контекстные 1-click кнопки под последним ответом ИИ: выбор счёта, разрешение конфликта и «Почему ты так решил?»."""
    if not st.session_state.messages:
        return
    last_msg = st.session_state.messages[-1]
    if last_msg.get("role") != "assistant" or last_msg.get("is_welcome"):
        return

    content_low = last_msg.get("content", "").lower()
    quick_buttons: list[tuple[str, str]] = []

    # 1. Если бот спросил, с какого счёта списать — показываем кнопки счетов активного клиента
    if "с какого счёта списать" in content_low or "с какого счета списать" in content_low:
        acc_info = st.session_state.bank_service.get_accounts()
        if acc_info.get("ok"):
            for idx, a in enumerate(acc_info.get("accounts", []), start=1):
                if a.get("balance") is not None:
                    tail = a["account"][-4:]
                    quick_buttons.append((f"💳 Счёт ...{tail} ({a['balance']:,.0f} BYN)".replace(",", " "), tail))
        quick_buttons.append(("Отмена", "Отмена"))

    # 2. Если бот предупредил о конфликте счетов (справочник vs история)
    elif "какой счёт использовать" in content_low or "какой счет использовать" in content_low:
        quick_buttons.append(("Из справочника (актуальный)", "Используй счёт из справочника"))
        quick_buttons.append(("Из прошлого платежа", "Используй счёт из прошлого платежа"))
        quick_buttons.append(("Отмена", "Отмена"))

    # 3. Всегда даём 1-click кнопку «Почему ты так решил?» (п. 3.3 ТЗ — 26 баллов!)
    if (
        "объяснение по последней операции" not in content_low
        and "мой вывод основан" not in content_low
        and "вот как я пришёл к этому выводу" not in content_low
        and "сформирован по правилам" not in content_low
    ):
        quick_buttons.append(("Почему ты так решил?", "Почему ты так решил?"))

    if quick_buttons:
        cols = st.columns(len(quick_buttons))
        for idx, (label, prompt_text) in enumerate(quick_buttons):
            with cols[idx]:
                if st.button(label, key=f"quick_reply_{len(st.session_state.messages)}_{idx}", use_container_width=True):
                    handle_user_prompt(prompt_text)


def render_payment_confirmation_card() -> None:
    """Карточка черновика: кнопки подтверждения только после ответа ИИ; после подтверждения карточка остаётся на экране."""
    draft = st.session_state.pending_draft
    if not draft:
        return

    status = draft.get("status")
    if status == "AWAITING_CONFIRMATION":
        if not st.session_state.messages:
            return
        last_msg = st.session_state.messages[-1]
        if last_msg.get("role") != "assistant" or not last_msg.get("requires_confirmation"):
            return

        st.markdown("---")
        st.subheader("Подтверждение действия (Статус: Черновик, ID 17040)")
        st.warning(
            "Кнопка подтверждения активна только после ответа нейронки. "
            "Средства не будут списаны до вашего явного подтверждения (кнопкой ниже или словом «Да» в чате)."
        )
    elif status == "CONFIRMED":
        st.markdown("---")
        st.subheader("Черновик подтверждён (Статус: Принят банком, ID 17042)")
        st.success(
            f"Платёж подтверждён и направлен в банк. "
            f"Документ №{draft.get('document_id', '—')} (референс: {draft.get('doc_reference', '—')})."
        )
    else:
        return

    with st.container(border=True):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**ID черновика:** `{draft['transfer_id']}`")
            st.markdown(f"**Счёт списания:** `{draft['from_account_id']}`")
            st.markdown(f"**Получатель:** {draft['recipient_name']}")
            st.markdown(f"**УНП получателя:** `{draft['recipient_unp']}`")
        with col_b:
            st.markdown(f"**Сумма:** **{draft['amount']:.2f} {draft['currency']}**")
            st.markdown(f"**БИК / Банк:** `{draft.get('recipient_bic', 'BPSBBY2X')}` / {draft['recipient_bank']}")
            st.markdown(f"**Счёт получателя:** `{draft['recipient_iban']}`")

        st.markdown(f"**Назначение платежа:** {draft['purpose']}")

        if status == "AWAITING_CONFIRMATION":
            btn_confirm, btn_cancel = st.columns(2)
            with btn_confirm:
                if st.button("Подтвердить действие и отправить в банк", type="primary", use_container_width=True):
                    res = st.session_state.bank_service.confirm_payment(draft["transfer_id"])
                    if res.get("ok"):
                        st.session_state.pending_draft = {
                            **draft,
                            "status": "CONFIRMED",
                            "document_id": res.get("document_id"),
                            "doc_reference": res.get("doc_reference"),
                        }
                        reply = (
                            f"Платёж `{draft['transfer_id']}` на сумму **{draft['amount']:.2f} {draft['currency']}** "
                            f"получателю **{draft['recipient_name']}** подтверждён и направлен в банк.\n"
                            f"- **Новый статус:** {res['status_name']} ({res['status_id']})\n"
                            f"- **Документ / референс:** №{res['document_id']} ({res['doc_reference']})\n"
                            f"- **Новый остаток по счёту `{draft['from_account_id']}`:** **{res['new_balance']:.2f} {res['currency']}**"
                        )
                    else:
                        reply = f"Не удалось провести платёж `{draft['transfer_id']}`: {res.get('message', 'ошибка')}."
                    st.session_state.messages.append(
                        {"role": "assistant", "content": reply, "trace": [], "requires_confirmation": False}
                    )
                    st.rerun()

            with btn_cancel:
                if st.button("Отменить действие", use_container_width=True):
                    st.session_state.bank_service.cancel_payment(draft["transfer_id"])
                    st.session_state.pending_draft = None
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": "Операция отменена пользователем через UI. Деньги не списаны, событие зафиксировано в журнале аудита.",
                            "trace": [],
                            "requires_confirmation": False,
                        }
                    )
                    st.rerun()


def handle_user_prompt(prompt: str) -> None:
    cleaned = prompt.strip()
    if not cleaned:
        return

    st.session_state.messages.append({"role": "user", "content": cleaned, "trace": []})
    history_for_agent = [
        {"role": m["role"], "content": m["content"], "trace": m.get("trace", [])}
        for m in st.session_state.messages[:-1]
    ]

    result = st.session_state.agent.run_turn(
        history_for_agent,
        cleaned,
        active_pending_draft=st.session_state.pending_draft,
    )
    if result.clear_pending_draft:
        # Если платёж был подтверждён текстом «Да» — оставляем карточку черновика на экране в статусе CONFIRMED
        confirm_step = next((t for t in result.trace if t.get("tool") == "confirm_payment" and t.get("result", {}).get("ok")), None)
        if confirm_step and st.session_state.pending_draft:
            cres = confirm_step["result"]
            st.session_state.pending_draft = {
                **st.session_state.pending_draft,
                "status": "CONFIRMED",
                "document_id": cres.get("document_id"),
                "doc_reference": cres.get("doc_reference"),
            }
        else:
            st.session_state.pending_draft = None
    elif result.pending_draft:
        st.session_state.pending_draft = result.pending_draft

    has_pending_confirmation = bool(
        st.session_state.pending_draft
        and st.session_state.pending_draft.get("status") == "AWAITING_CONFIRMATION"
        and not result.clear_pending_draft
    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.reply,
            "trace": result.trace,
            "mode": result.mode,
            "privacy_mode": result.privacy_mode,
            "masked_tokens": result.masked_tokens,
            "requires_confirmation": has_pending_confirmation,
        }
    )
    st.rerun()


def render_top_metrics() -> None:
    client = st.session_state.bank_service.get_active_client() or {}
    snapshot = st.session_state.bank_service.get_snapshot()
    acc_info = st.session_state.bank_service.get_accounts() if not st.session_state.bank_service.simulate_error_500 else None
    total_bal = (
        sum(float(a["balance"]) for a in acc_info.get("accounts", []) if a.get("balance") is not None)
        if acc_info and acc_info.get("ok")
        else None
    )
    privacy_short = (
        "🔒 Zero-PII Router"
        if st.session_state.agent.privacy_mode == PRIVACY_MODE_INTENT_ROUTER
        else "🎭 PII-Маскирование"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Активный клиент", client.get("name", "—")[:26], f"УНП {client.get('unp', '—')}")
    with c2:
        bal_str = f"{total_bal:,.2f} BYN".replace(",", " ") if total_bal is not None else "Ошибка 500 (симуляция)"
        st.metric("Баланс (локально)", bal_str, "Скрыт от LLM")
    with c3:
        st.metric("Режим защиты LLM", privacy_short, f"{st.session_state.agent.model} · localhost")
    with c4:
        st.metric("Журнал аудита", f"{len(snapshot.get('audit_log', []))} событий", "logs/audit_events.jsonl")


def render_xray_panel() -> None:
    st.subheader("Рентген: приватность, логика и аудит")
    snapshot = st.session_state.bank_service.get_snapshot()

    privacy_keys = list(PRIVACY_LABELS.keys())
    current_privacy = getattr(st.session_state.agent, "privacy_mode", PRIVACY_MODE_INTENT_ROUTER)
    selected_privacy = st.radio(
        "Режим защиты банковских данных от LLM",
        options=privacy_keys,
        index=privacy_keys.index(current_privacy) if current_privacy in privacy_keys else 0,
        format_func=lambda k: PRIVACY_LABELS[k],
    )
    if selected_privacy != current_privacy:
        st.session_state.agent.set_privacy_mode(selected_privacy)
        sync_welcome_message(reset_chat=False)
        st.rerun()

    if selected_privacy == PRIVACY_MODE_INTENT_ROUTER:
        st.success("Zero-PII: в LLM уходит только текст запроса. Балансы, IBAN и УНП не передаются в ИИ.")
    else:
        st.info("PII-Маскирование: перед отправкой в LLM все суммы, IBAN, УНП и ФИО заменяются на токены.")

    clients = st.session_state.bank_service.get_clients()
    client_ids = [int(c["id"]) for c in clients]
    client_labels = {
        int(c["id"]): f"{c['type'].get('nameShort', '')} | {c['name']} ({c['id']})"
        for c in clients
    }
    selected_id = st.selectbox(
        "Активный клиент",
        options=client_ids,
        index=client_ids.index(st.session_state.bank_service.active_client_id)
        if st.session_state.bank_service.active_client_id in client_ids
        else 0,
        format_func=lambda cid: client_labels.get(cid, str(cid)),
    )
    if int(selected_id) != int(st.session_state.bank_service.active_client_id):
        st.session_state.bank_service.set_active_client(int(selected_id))
        st.session_state.pending_draft = None
        sync_welcome_message(reset_chat=True)
        st.rerun()

    sim_500 = st.toggle(
        "Имитировать сбой API (Ошибка 500)",
        value=st.session_state.bank_service.simulate_error_500,
    )
    if sim_500 != st.session_state.bank_service.simulate_error_500:
        st.session_state.bank_service.set_simulate_error_500(sim_500)
        st.rerun()

    if st.button("🔄 Сбросить демо-данные и чат", use_container_width=True):
        st.session_state.bank_service.reset_demo_data()
        st.session_state.pending_draft = None
        sync_welcome_message(reset_chat=True)
        st.rerun()

    tab_trace, tab_audit, tab_acc, tab_sec = st.tabs(
        ["Трассировка", "Журнал аудита", "Балансы и прогноз", "Безопасность (ТЗ)"]
    )

    with tab_trace:
        last_assistant = next((m for m in reversed(st.session_state.messages) if m["role"] == "assistant"), None)
        traces = last_assistant.get("trace", []) if last_assistant else []
        masked_tokens = last_assistant.get("masked_tokens", {}) if last_assistant else {}
        if masked_tokens:
            with st.expander(f"Замаскированные токены ({len(masked_tokens)} шт. скрыто от LLM)", expanded=False):
                st.code(json.dumps(masked_tokens, ensure_ascii=False, indent=2), language="json")
        if not traces:
            st.info("На последнем шаге вызовы инструментов не выполнялись.")
        else:
            for item in traces:
                with st.expander(f"Шаг {item['step']}: `{item['tool']}`", expanded=True):
                    st.markdown("**Аргументы:**")
                    st.code(json.dumps(item["arguments"], ensure_ascii=False, indent=2), language="json")
                    if "sent_to_llm_masked" in item:
                        st.markdown("**Что реально увидела LLM (замаскировано):**")
                        st.code(json.dumps(item["sent_to_llm_masked"], ensure_ascii=False, indent=2), language="json")
                    st.markdown("**Ответ API / инструмента (локальный контур):**")
                    st.code(json.dumps(item["result"], ensure_ascii=False, indent=2), language="json")

    with tab_audit:
        audit_entries = snapshot.get("audit_log", [])
        if not audit_entries:
            st.info("Событий в журнале аудита пока нет.")
        else:
            st.download_button(
                "⬇️ Скачать аудит (JSONL)",
                data=st.session_state.bank_service.export_audit_jsonl(),
                file_name="audit_events.jsonl",
                mime="application/json",
                use_container_width=True,
            )
            for entry in reversed(audit_entries[-25:]):
                st.markdown(
                    f"- `{entry['timestamp']}` | **{entry['event_type']}** | "
                    f"актор: `{entry['actor']}` | статус: `{entry['status']}`"
                )
                if entry.get("details"):
                    st.caption(json.dumps(entry["details"], ensure_ascii=False))

    with tab_acc:
        acc_info = st.session_state.bank_service.get_accounts()
        if acc_info.get("ok"):
            for a in acc_info.get("accounts", []):
                if a.get("balance") is not None:
                    st.markdown(f"- `{a['account']}`: **{a['balance']:,.2f} {a['currency']}**".replace(",", " "))
                else:
                    st.markdown(f"- `{a['account']}`: *остаток отсутствует в balances*")

            fc = st.session_state.bank_service.get_cashflow_forecast()
            if fc.get("ok"):
                summ = fc["summary"]
                st.markdown("**Визуализация финансового прогноза (BYN):**")
                st.bar_chart(
                    {
                        "1. Текущий баланс": [summ["total_balance_byn"]],
                        "2. Избранные платежи": [summ["total_favorite_payments_byn"]],
                        "3. Все расходы периода": [summ["total_all_payments_byn"]],
                        "4. Остаток (после избранных)": [max(0.0, summ["projected_after_favorites_byn"])],
                    },
                    height=210,
                )
        else:
            st.warning(acc_info.get("message", "Ошибка получения балансов"))

    with tab_sec:
        st.markdown("**Соответствие регуляторным требованиям банка (п. 5.1 ТЗ):**")
        st.markdown(
            "- **Синтетические данные:** используются только мок-профили (`data/mock_db.json`), реальных ПДн нет.\n"
            f"- **Защищённый локальный контур (п. 5.1.2):** LLM работает на `{st.session_state.agent.base_url}`; внешние URL заблокированы в коде (`validate_loopback_base_url`).\n"
            "- **Защита балансов и ПДн от LLM:** переключение между **Zero-PII Intent Router** (ИИ не видит БД) и **PII-Маскированием** (`[SUM_1]`, `[IBAN_1]`, `[UNP_1]`).\n"
            "- **Двойной контур подтверждения (п. 5.1.3 / 5.1.6):** модель не имеет доступа к `confirm_payment` (`DISALLOWED_LLM_TOOLS`); UI-кнопка подтверждения появляется только после ответа ИИ.\n"
            "- **Аудит и прозрачность (п. 3.2 / 3.3):** все вызовы API и подтверждения пишутся в `logs/audit_events.jsonl`."
        )


def main() -> None:
    init_state()

    st.title("🏦 FinMate — AI-агент бизнес-банка ИП")
    render_top_metrics()

    with st.expander("Быстрые сценарии для проверки (8 кейсов)", expanded=False):
        demo_prompts = [
            ("1.2 Ловушка: 2 счета ИП", "Переведи 500 рублей в ООО Альфа за канцтовары"),
            ("1.3 Отрицательная сумма (-1500)", "Переведи -1500 рублей в ООО Бета за услуги"),
            ("2.2 Повтор последнего платежа", "Повтори мой последний платёж"),
            ("3.1 Все последние платежи", "Покажи все мои последние платежи"),
            ("5.1 Финансовый прогноз", "Хватит ли мне денег до конца месяца, если я повторю все свои избранные платежи или потрачу столько же, сколько за прошлую неделю?"),
            ("6.1 Битый БИК и пустые счета (БМЗ)", "Подготовь перевод на 1000 рублей для ОАО БМЗ"),
            ("6.3 Одинаковые директора", "Найди реквизиты компании, где руководитель Хмурый Виктор Александрович"),
            ("7.1 Почему ты так решил?", "Почему ты так решил?"),
        ]
        cols = st.columns(4)
        for idx, (label, prompt_text) in enumerate(demo_prompts):
            with cols[idx % 4]:
                if st.button(label, use_container_width=True):
                    handle_user_prompt(prompt_text)

    st.markdown("---")

    chat_col, xray_col = st.columns([1.45, 1.0], gap="large")

    with chat_col:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        render_quick_reply_actions()
        render_payment_confirmation_card()

        user_input = st.chat_input("Напишите запрос (например: «Покажи баланс», «Повтори последний платёж» или «Да» / «Нет»)...")
        if user_input:
            handle_user_prompt(user_input)

    with xray_col:
        render_xray_panel()


if __name__ == "__main__":
    main()
