import asyncio

from backend.core.schemas import DecisionRecord, TransactionEvent
from backend.services.graph_models.null_scorer import NullScorer
from backend.services.investigation.investigation_service import InvestigationService
from backend.services.investigation.temporal_graph_store import TemporalGraphStore

EVENT = TransactionEvent.model_construct(
    transaction_id=1, sender_id="A", receiver_id="B", timestamp="2022-09-02T00:00:00", amount_paid=1.0)


def decision(**changes):
    values = dict(transaction_id=1, risk_score=0.4, risk_band="medium", decision="monitor",
                  escalation_required=True, model_version="m", feature_version="f",
                  threshold_version="t", scoring_timestamp="now", latency_ms=1.0)
    return DecisionRecord(**(values | changes))


class Broken(NullScorer):
    def score(self, *args, **kwargs):
        raise RuntimeError("boom")


def run(scorer, store, record, **options):
    async def go():
        results = []
        service = InvestigationService(store, scorer, results.append, **options)
        service.start()
        accepted = service.submit(EVENT, record)
        await service.stop()
        return accepted, results

    return asyncio.run(go())


def history():
    store = TemporalGraphStore()
    store.add_events([EVENT.model_construct(transaction_id=0, sender_id="A", receiver_id="B",
                                            timestamp="2022-09-01T00:00:00", amount_paid=1.0)])
    return store


def test_cold_start_has_no_score():
    _, results = run(NullScorer(), TemporalGraphStore(), decision())

    assert results[0].graph_availability.value == "graph_unavailable_cold_start"
    assert results[0].graph_risk_score is None


def test_failure_never_changes_the_decision():
    record = decision()
    before = record.model_dump()
    _, results = run(Broken(), history(), record)

    assert results[0].investigation_status == "failed"
    assert record.model_dump() == before


def test_only_escalated_decisions_are_queued():
    accepted, results = run(NullScorer(), history(), decision(escalation_required=False))

    assert not accepted and results == []
