from backend.core.schemas import (
    DecisionRecord, GraphAvailability, InvestigationReport, InvestigationResult,
    ShapExplanation, TransactionEvent,
)
from backend.services.explainability.report_builder import build_report

EVENT = TransactionEvent(
    event_id="e1", transaction_id=1, timestamp="2022-09-01T00:00:00Z",
    from_bank="1", from_account="A", sender_id="1::A", to_bank="2", to_account="B", receiver_id="2::B",
    amount_paid=10.0, amount_paid_log=2.4, payment_currency="US Dollar",
    amount_received=10.0, amount_received_log=2.4, receiving_currency="US Dollar",
    payment_format="ACH", is_cross_bank=1, is_currency_conversion=0, is_self_transfer=0,
    hour=0, day_of_week=3, day_of_month=1, sim_metadata={"is_laundering": 1},
)
DECISION = DecisionRecord(
    transaction_id=1, risk_score=0.4, risk_band="medium", decision="monitor", escalation_required=True,
    model_version="m", feature_version="f", threshold_version="t", scoring_timestamp="now", latency_ms=1.0,
)
EXPLANATION = ShapExplanation(
    base_value=0.0, margin=0.0, top_positive=[], top_negative=[], grouped_categorical={}, metadata={},
)


def test_cold_start_report_says_so_and_keeps_the_score():
    investigation = InvestigationResult(
        investigation_id="i1", transaction_id=1, graph_risk_score=0.9,
        graph_availability=GraphAvailability.UNAVAILABLE_COLD_START, investigation_status="completed",
        nodes_examined=0, edges_examined=0, lookback_window=0, max_hops=0, graph_statistics={},
        suspicious_patterns=[], relevant_counterparties=[], model_version="g", processing_latency=1.0,
    )
    report = build_report(EVENT, DECISION, EXPLANATION, investigation)

    assert "Graph evidence is unavailable" in report.narrative
    assert report.xgboost_score == 0.4
    assert report.graph_score is None
    assert report.transaction.sim_metadata is None


def test_report_fields_do_not_change_unnoticed():
    assert set(InvestigationReport.model_fields) == {
        "transaction", "decision", "investigation", "explanation", "xgboost_score", "graph_score",
        "rule_hits", "narrative", "limitations", "versions", "created_at",
    }
