import pytest

from backend.core.config import get_settings
from backend.core.schemas import FeatureRow
from backend.services.graph_models.null_scorer import NullScorer
from backend.services.inference.registry import TabularRuntime
from backend.services.inference.risk_policy import RiskPolicy
from backend.services.pipeline.event_bus import EventBus
from backend.services.pipeline.orchestrator import PipelineOrchestrator
from backend.services.rules.config import (
    RulesConfig,
    load_rules_config,
)
from backend.services.rules.engine import RuleEngine
from backend.services.storage.sqlite_storage import SQLiteStorage
from backend.tests.test_rule_temporal_index import T0, T1, event


def make_engine(enabled=True):
    config = load_rules_config().model_dump()

    config["graph_escalation_enabled"] = enabled

    for name, rule in config["graph_rules"].items():
        rule["enabled"] = name == "fan_in"

    config["graph_rules"]["fan_in"][
        "min_unique_accounts"
    ] = 3

    return RuleEngine(
        RulesConfig.model_validate(config)
    )


def feature_rows(events):
    return [
        FeatureRow(
            transaction_id=item.transaction_id,
            features={},
        )
        for item in events
    ]


def test_feature_only_hits_do_not_trigger_graph():
    engine = make_engine()

    transaction = event(1, "A", "B", T0)

    features = FeatureRow(
        transaction_id=1,
        features={
            "sender_tx_count_1h": 12.0,
            "is_new_counterparty": 1.0,
            "sender_pass_through_ratio_1h": 0.95,
        },
    )

    hits = engine.process_batch(
        [transaction],
        [features],
    )[1]

    assert len(hits) == 2

    assert all(
        hit.family == "feature"
        for hit in hits
    )

    assert not engine.graph_triggered(hits)


def test_warmup_contributes_to_graph_state():
    engine = make_engine()

    warmup = [
        event(1, "A", "D", T0),
        event(2, "B", "D", T0),
    ]

    assert engine.process_batch(
        warmup,
        feature_rows(warmup),
        warmup_ids={1, 2},
    ) == {}

    active = [
        event(3, "C", "D", T1),
    ]

    hits = engine.process_batch(
        active,
        feature_rows(active),
    )[3]

    assert any(
        hit.rule_id == "G01_FAN_IN"
        for hit in hits
    )

    assert engine.graph_triggered(hits)


def test_same_timestamp_batch_isolation():
    engine = make_engine()

    batch = [
        event(1, "A", "D", T0),
        event(2, "B", "D", T0),
        event(3, "C", "D", T0),
    ]

    results = engine.process_batch(
        batch,
        feature_rows(batch),
    )

    assert all(
        not hits
        for hits in results.values()
    )

    later = [
        event(4, "E", "D", T1),
    ]

    hits = engine.process_batch(
        later,
        feature_rows(later),
    )[4]

    assert engine.graph_triggered(hits)


def test_rule_engine_alignment():
    engine = make_engine()

    with pytest.raises(
        ValueError,
        match="alignment",
    ):
        engine.process_batch(
            [event(1, "A", "B", T0)],
            [
                FeatureRow(
                    transaction_id=2,
                    features={},
                )
            ],
        )


def test_mixed_rule_timestamps_rejected():
    engine = make_engine()

    events = [
        event(1, "A", "B", T0),
        event(2, "B", "C", T1),
    ]

    with pytest.raises(
        ValueError,
        match="identical timestamps",
    ):
        engine.process_batch(
            events,
            feature_rows(events),
        )


class FixedScorer:
    model_version = "test-fixed"
    feature_version = "f4_v1"

    def score_rows(self, rows):
        return [0.0] * len(rows)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "budget_available"),
    [
        (True, True),
        (True, False),
        (False, True),
    ],
)
async def test_pipeline_graph_escalation(
    tmp_path,
    enabled,
    budget_available,
):
    config = get_settings().risk_policy

    assert config is not None

    policy = RiskPolicy(config)

    if not budget_available:
        policy.available_tokens = 0.0
        policy.budget_rate = 0.0

    runtime = TabularRuntime(
        scorer=FixedScorer(),
        policy=policy,
        threshold_source="test",
        model_dir=tmp_path,
    )

    storage = SQLiteStorage(
        tmp_path / "rules.sqlite",
        run_id="rules-test",
    )

    pipeline = PipelineOrchestrator(
        runtime=runtime,
        storage=storage,
        event_bus=EventBus(),
        graph_scorer=NullScorer(),
        rule_engine=make_engine(enabled),
    )

    stats = await pipeline.run(
        [
            event(1, "A", "D", T0),
            event(2, "B", "D", T0),
            event(3, "C", "D", T1),
        ],
        warmup_ids={1, 2},
    )

    assert stats.received == 3
    assert stats.warmup == 2
    assert stats.scored == 1
    assert stats.alerts == 0

    decision = storage.get_decision(3)

    assert decision is not None
    assert decision.risk_score == 0.0
    assert decision.decision == "clear"

    assert decision.escalation_required == enabled

    assert decision.escalation_reason == (
        "GRAPH_RULE" if enabled else None
    )

    assert decision.investigation_deferred == (
        enabled and not budget_available
    )

    assert storage.get_decision(1) is None
    assert storage.get_decision(2) is None

    assert storage.count_decisions() == 1
