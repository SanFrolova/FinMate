from typing import Literal, Optional
from pydantic import BaseModel, Field


class BusinessAccount(BaseModel):
    id: str
    title: str
    iban: str
    currency: str = "BYN"
    balance: float
    daily_transfer_limit: float
    spent_today: float = 0.0
    is_frozen: bool = False


class Counterparty(BaseModel):
    id: str
    name: str
    unp: str
    iban: str
    bank: str
    default_purpose: str


class BankTransaction(BaseModel):
    id: str
    date: str
    account_id: str
    counterparty_id: Optional[str] = None
    counterparty_name: str
    counterparty_unp: Optional[str] = None
    counterparty_iban: Optional[str] = None
    amount: float
    currency: str = "BYN"
    category: str
    purpose: str


class ScheduledObligation(BaseModel):
    id: str
    due_date: str
    type: Literal["expense", "income"]
    title: str
    amount: float
    currency: str = "BYN"
    account_id: str
    confirmed_by_contract: bool = True


class PendingPaymentDraft(BaseModel):
    transfer_id: str
    from_account_id: str
    from_account_title: str
    recipient_name: str
    recipient_unp: str
    recipient_iban: str
    recipient_bank: str
    purpose: str
    amount: float
    fee: float = 0.0
    currency: str = "BYN"
    status: Literal["AWAITING_CONFIRMATION", "CONFIRMED", "CANCELLED"] = "AWAITING_CONFIRMATION"
    created_at: str


class AuditEvent(BaseModel):
    timestamp: str
    event_type: str
    actor: str
    status: str
    details: dict = Field(default_factory=dict)