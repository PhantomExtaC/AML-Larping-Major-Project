from typing import Literal

from pydantic import BaseModel

from backend.core.schemas import DecisionRecord, GraphAvailability


class TransactionView(BaseModel):
    event_id: str
    transaction_id: int
    timestamp: str
    from_bank: str
    from_account: str
    sender_id: str
    to_bank: str
    to_account: str
    receiver_id: str
    amount_paid: float
    amount_paid_log: float
    payment_currency: str
    amount_received: float
    amount_received_log: float
    receiving_currency: str
    same_currency_amount_delta: float | None = None
    payment_format: str
    is_cross_bank: int
    is_currency_conversion: int
    is_self_transfer: int
    hour: int
    day_of_week: int
    day_of_month: int


class ScoredTransaction(BaseModel):
    transaction: TransactionView
    decision: DecisionRecord


class TransactionPage(BaseModel):
    items: list[ScoredTransaction]
    limit: int
    offset: int


class GraphStatisticsView(BaseModel):
    fan_in: int | None = None
    fan_out: int | None = None
    cycles: int | None = None


class InvestigationView(BaseModel):
    investigation_id: str
    transaction_id: int
    graph_risk_score: float | None
    graph_availability: GraphAvailability
    investigation_status: str
    nodes_examined: int
    edges_examined: int
    lookback_window: int
    max_hops: int
    graph_statistics: GraphStatisticsView
    suspicious_patterns: list[str]
    relevant_counterparties: list[str]
    model_version: str
    processing_latency: float


class InvestigationResponse(BaseModel):
    transaction_id: int
    attempt: int
    status: Literal["completed", "failed"]
    result: InvestigationView | None = None
    error_message: str | None = None
