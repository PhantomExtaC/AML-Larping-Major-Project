from typing import Literal

from pydantic import BaseModel, Field

from backend.core.schemas import DecisionRecord, GraphAvailability, SimulationStatus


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

class ReplayRequest(BaseModel):
    source: Literal["ibm", "styx"] = "ibm"
    max_events: int = Field(default=2000, ge=1, le=10000)


class ReplayStatus(SimulationStatus):
    run_id: str
    phase: Literal[
        "idle",
        "preparing",
        "running",
        "completed",
        "failed",
        "cancelled",
    ]
    source: Literal["ibm", "styx"] | None = None
    error: str | None = None


class TabularModelView(BaseModel):
    family: str
    model_version: str
    feature_version: str
    n_features: int


class ModelStatus(BaseModel):
    loaded: bool = False
    tabular: TabularModelView | None = None
    threshold_source: str | None = None
    graph_scorer: str | None = None


class ReplayMetrics(BaseModel):
    received: int = 0
    warmup: int = 0
    scored: int = 0
    alerts: int = 0
    escalated: int = 0
    deferred: int = 0
    investigations_completed: int = 0
    investigations_failed: int = 0
    persisted_decisions: int = 0
    persisted_alerts: int = 0
    published_messages: int = 0
    dropped_notifications: int = 0
    subscribers: int = 0
