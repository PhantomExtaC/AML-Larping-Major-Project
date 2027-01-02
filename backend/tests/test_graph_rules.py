import pytest
from pydantic import ValidationError

from backend.core.schemas import FeatureRow
from backend.services.rules.base import RuleContext
from backend.services.rules.config import (
    RulesConfig,
    load_rules_config,
)
from backend.services.rules.graph_rules import GraphRuleScorer
from backend.tests.test_rule_temporal_index import (
    T0,
    T1,
    T100,
    event,
)


def make_scorer():
    data = load_rules_config().model_dump()

    data["graph_rules"]["fan_in"][
        "min_unique_accounts"
    ] = 3

    data["graph_rules"]["fan_out"][
        "min_unique_accounts"
    ] = 3

    data["graph_rules"]["dormant_reactivation"][
        "min_idle_seconds"
    ] = 60

    return GraphRuleScorer(
        RulesConfig.model_validate(data)
    )


def evaluate(scorer, transaction):
    context = RuleContext(
        FeatureRow(
            transaction_id=transaction.transaction_id,
            features={},
        )
    )

    return {
        hit.rule_id: hit
        for hit in scorer.check(transaction, context)
    }


def history(scorer, transactions):
    scorer.begin_batch(transactions[0].timestamp)
    scorer.commit_batch(transactions)


def test_fan_in():
    scorer = make_scorer()

    history(scorer, [
        event(1, "A", "D", T0),
        event(2, "B", "D", T0),
    ])

    scorer.begin_batch(T1)

    hits = evaluate(
        scorer,
        event(3, "C", "D", T1),
    )

    assert "G01_FAN_IN" in hits

    assert hits["G01_FAN_IN"].evidence[
        "unique_senders_with_current"
    ] == 3.0


def test_existing_peer_not_counted_twice():
    scorer = make_scorer()

    history(scorer, [
        event(1, "A", "D", T0),
        event(2, "B", "D", T0),
    ])

    scorer.begin_batch(T1)

    hits = evaluate(
        scorer,
        event(3, "A", "D", T1),
    )

    assert "G01_FAN_IN" not in hits


def test_fan_out():
    scorer = make_scorer()

    history(scorer, [
        event(1, "A", "B", T0),
        event(2, "A", "C", T0),
    ])

    scorer.begin_batch(T1)

    hits = evaluate(
        scorer,
        event(3, "A", "D", T1),
    )

    assert "G02_FAN_OUT" in hits


def test_rapid_pass_through():
    scorer = make_scorer()

    history(scorer, [
        event(1, "A", "B", T0, 100.0),
    ])

    scorer.begin_batch(T1)

    transaction = event(
        2, "B", "C", T1
    ).model_copy(
        update={"amount_paid": 90.0}
    )

    hits = evaluate(scorer, transaction)

    assert "G03_RAPID_PASS_THROUGH" in hits

    assert hits["G03_RAPID_PASS_THROUGH"].evidence[
        "outgoing_incoming_ratio"
    ] == pytest.approx(0.9)


def test_cross_currency_not_compared():
    scorer = make_scorer()

    history(scorer, [
        event(1, "A", "B", T0, 100.0, "Euro"),
    ])

    scorer.begin_batch(T1)

    transaction = event(
        2, "B", "C", T1
    ).model_copy(
        update={"payment_currency": "US Dollar"}
    )

    assert "G03_RAPID_PASS_THROUGH" not in evaluate(
        scorer,
        transaction,
    )


def test_dormant_reactivation():
    scorer = make_scorer()

    history(scorer, [
        event(1, "A", "B", T0),
    ])

    scorer.begin_batch(T100)

    hits = evaluate(
        scorer,
        event(2, "A", "C", T100),
    )

    assert "G04_DORMANT_REACTIVATION" in hits

    assert "G04_DORMANT_REACTIVATION" not in evaluate(
        scorer,
        event(3, "NEW", "C", T100),
    )


def test_repeated_reciprocal():
    scorer = make_scorer()

    history(scorer, [
        event(1, "A", "B", T0),
        event(2, "B", "A", T0),
        event(3, "B", "A", T0),
    ])

    scorer.begin_batch(T1)

    hits = evaluate(
        scorer,
        event(4, "A", "B", T1),
    )

    assert "G05_REPEATED_RECIPROCAL" in hits


def test_disabled_graph_rules():
    data = load_rules_config().model_dump()

    for rule in data["graph_rules"].values():
        rule["enabled"] = False

    scorer = GraphRuleScorer(
        RulesConfig.model_validate(data)
    )

    history(scorer, [
        event(1, "A", "B", T0),
    ])

    scorer.begin_batch(T1)

    assert evaluate(
        scorer,
        event(2, "B", "C", T1),
    ) == {}


def test_same_timestamp_edges_not_visible():
    scorer = make_scorer()

    scorer.begin_batch(T0)

    assert evaluate(
        scorer,
        event(1, "A", "B", T0),
    ) == {}

    assert "G03_RAPID_PASS_THROUGH" not in evaluate(
        scorer,
        event(2, "B", "C", T0),
    )


def test_self_transfer_not_graph_hit():
    scorer = make_scorer()

    scorer.begin_batch(T0)

    assert evaluate(
        scorer,
        event(1, "A", "A", T0),
    ) == {}


def test_mismatched_feature_row():
    scorer = make_scorer()

    scorer.begin_batch(T0)

    context = RuleContext(
        FeatureRow(
            transaction_id=2,
            features={},
        )
    )

    with pytest.raises(
        ValueError,
        match="IDs differ",
    ):
        scorer.check(
            event(1, "A", "B", T0),
            context,
        )


def test_invalid_ratio_configuration():
    data = load_rules_config().model_dump()

    rule = data["graph_rules"]["rapid_pass_through"]

    rule["min_ratio"] = 2.0
    rule["max_ratio"] = 1.0

    with pytest.raises(ValidationError):
        RulesConfig.model_validate(data)
