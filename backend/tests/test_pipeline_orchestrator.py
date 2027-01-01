import pytest

from backend.core.config import get_settings
from backend.services.graph_models.null_scorer import NullScorer
from backend.services.inference.registry import TabularRuntime
from backend.services.inference.risk_policy import RiskPolicy
from backend.services.pipeline.event_bus import EventBus
from backend.services.pipeline.orchestrator import (
    PipelineOrchestrator,
    timestamp_batches,
)
from backend.services.pipeline.sources import StyxEventSource
from backend.services.storage.sqlite_storage import SQLiteStorage


class ControlledScorer:
    model_version = "test-model"
    feature_version = "f4_v1"

    def __init__(self, high_risk_ids=()):
        self.high_risk_ids = set(high_risk_ids)
        self.rows = []

    def score_rows(self, rows):
        self.rows.extend(rows)

        return [
            0.99 if row.transaction_id in self.high_risk_ids
            else 0.001
            for row in rows
        ]


class BrokenGraphScorer(NullScorer):
    def score(self, *args, **kwargs):
        raise RuntimeError("Injected graph failure")


def make_event(transaction_id, timestamp):
    return StyxEventSource.adapt({
        "transaction_id": f"TX-{transaction_id:012d}",
        "timestamp_epoch": timestamp,
        "source_bank": "BNK-000001",
        "source_account": "ACC-00000001",
        "destination_bank": "BNK-000002",
        "destination_account": "ACC-00000002",
        "amount_sent": {
            "minor_units": 10000,
            "currency": "USD",
        },
        "amount_received": {
            "minor_units": 10000,
            "currency": "USD",
        },
        "payment_format": "Wire",
    })


def build_pipeline(
    tmp_path,
    high_risk_ids=(),
    graph_scorer=None,
    graph_store=None,
):
    scorer = ControlledScorer(high_risk_ids)

    config = get_settings().risk_policy
    assert config is not None

    runtime = TabularRuntime(
        scorer=scorer,
        policy=RiskPolicy(config),
        threshold_source="test",
        model_dir=tmp_path,
    )

    storage = SQLiteStorage(
        tmp_path / "pipeline.sqlite3",
        run_id="test-run",
    )

    bus = EventBus()

    pipeline = PipelineOrchestrator(
        runtime=runtime,
        storage=storage,
        event_bus=bus,
        graph_scorer=(
            graph_scorer
            if graph_scorer is not None
            else NullScorer()
        ),
        graph_store=graph_store,
    )

    return pipeline, storage, bus, scorer


def test_timestamp_batching():
    events = [
        make_event(1, 1661990400),
        make_event(2, 1661990400),
        make_event(3, 1661990460),
    ]

    batches = list(timestamp_batches(events))

    assert [len(batch) for batch in batches] == [2, 1]


def test_out_of_order_rejected():
    events = [
        make_event(1, 1661990460),
        make_event(2, 1661990400),
    ]

    with pytest.raises(ValueError, match="out of order"):
        list(timestamp_batches(events))


@pytest.mark.asyncio
async def test_every_scored_event_gets_decision(tmp_path):
    pipeline, storage, bus, _ = build_pipeline(tmp_path)

    subscriber = bus.subscribe()

    events = [
        make_event(1, 1661990400),
        make_event(2, 1661990400),
        make_event(3, 1661990460),
    ]

    stats = await pipeline.run(events)

    assert stats.scored == 3
    assert storage.count_decisions() == 3

    for transaction_id in [1, 2, 3]:
        assert storage.get_decision(transaction_id) is not None

        message = subscriber.receive_nowait()

        assert message.message_type == "transaction_scored"
        assert message.transaction_id == transaction_id


@pytest.mark.asyncio
async def test_same_timestamp_feature_isolation(tmp_path):
    pipeline, _, _, scorer = build_pipeline(tmp_path)

    events = [
        make_event(1, 1661990400),
        make_event(2, 1661990400),
        make_event(3, 1661990460),
    ]

    await pipeline.run(events)

    assert scorer.rows[0].features["sender_tx_count_1h"] == 0
    assert scorer.rows[1].features["sender_tx_count_1h"] == 0
    assert scorer.rows[2].features["sender_tx_count_1h"] == 2


@pytest.mark.asyncio
async def test_warmup_does_not_increase_scored_count(tmp_path):
    pipeline, storage, bus, scorer = build_pipeline(tmp_path)

    subscriber = bus.subscribe()

    events = [
        make_event(1, 1661990400),
        make_event(2, 1661990460),
    ]

    stats = await pipeline.run(
        events,
        warmup_ids={1},
    )

    assert stats.received == 2
    assert stats.warmup == 1
    assert stats.scored == 1

    assert storage.get_decision(1) is None
    assert storage.get_decision(2) is not None

    assert scorer.rows[0].features["sender_tx_count_1h"] == 1

    assert subscriber.receive_nowait().transaction_id == 2


@pytest.mark.asyncio
async def test_duplicate_id_rejected(tmp_path):
    pipeline, storage, _, _ = build_pipeline(tmp_path)

    events = [
        make_event(1, 1661990400),
        make_event(1, 1661990400),
    ]

    with pytest.raises(ValueError, match="Duplicate"):
        await pipeline.run(events)

    assert storage.count_decisions() == 0


@pytest.mark.asyncio
async def test_graph_failure_preserves_initial_decision(tmp_path):
    pipeline, storage, _, _ = build_pipeline(
        tmp_path,
        high_risk_ids={2},
        graph_scorer=BrokenGraphScorer(),
    )

    events = [
        make_event(1, 1661990400),
        make_event(2, 1661990460),
    ]

    stats = await pipeline.run(events)

    decision = storage.get_decision(2)

    assert decision is not None
    assert decision.risk_score == 0.99
    assert decision.decision == "alert"
    assert decision.escalation_required

    investigation = storage.get_investigation(2)

    assert investigation is not None
    assert investigation["status"] == "failed"

    assert stats.investigations_failed == 1
    assert stats.scored == 2

    assert storage.count_decisions() == 2


@pytest.mark.asyncio
async def test_result_is_published_before_graph_work(tmp_path):
    pipeline, storage, bus, _ = build_pipeline(
        tmp_path,
        high_risk_ids={1},
    )

    subscriber = bus.subscribe()

    original_add_events = pipeline.graph_store.add_events

    observed = []

    def checked_add_events(events):
        for event in events:
            assert storage.get_decision(
                event.transaction_id
            ) is not None

        message = subscriber.receive_nowait()

        assert message.message_type == "transaction_scored"
        observed.append(message.transaction_id)

        original_add_events(events)

    pipeline.graph_store.add_events = checked_add_events

    await pipeline.run([
        make_event(1, 1661990400),
    ])

    assert observed == [1]
