import pytest
from pydantic import ValidationError

from backend.core.schemas import FeatureRow
from backend.services.rules.base import RuleContext
from backend.services.rules.config import (
    RuleCondition,
    RulesConfig,
    load_rules_config,
)
from backend.services.rules.feature_rules import FeatureRuleScorer
from backend.tests.test_storage_queries import make_event


def context_for(features, transaction_id=1):
    return RuleContext(
        feature_row=FeatureRow(
            transaction_id=transaction_id,
            features=features,
        )
    )


def matching_features():
    return {
        "sender_tx_count_1h": 12.0,
        "is_new_counterparty": 1.0,
        "sender_pass_through_ratio_1h": 0.95,
    }


def test_configuration_loads():
    config = load_rules_config()

    assert config.version == "rules_v1"
    assert len(config.feature_rules) == 2
    assert not config.graph_escalation_enabled


def test_feature_rules_match():
    scorer = FeatureRuleScorer()

    hits = scorer.check(
        make_event(1),
        context_for(matching_features()),
    )

    assert [hit.rule_id for hit in hits] == [
        "F01_NEW_COUNTERPARTY_BURST",
        "F02_HIGH_PASS_THROUGH",
    ]

    assert all(
        hit.family == "feature"
        for hit in hits
    )

    assert hits[0].evidence[
        "sender_tx_count_1h"
    ] == 12.0


def test_no_matching_rules():
    scorer = FeatureRuleScorer()

    hits = scorer.check(
        make_event(1),
        context_for({
            "sender_tx_count_1h": 0.0,
            "is_new_counterparty": 0.0,
            "sender_pass_through_ratio_1h": 0.0,
        }),
    )

    assert hits == []


@pytest.mark.parametrize(
    "invalid_value",
    [None, float("nan"), float("inf"), "invalid", True],
)
def test_invalid_feature_values(invalid_value):
    scorer = FeatureRuleScorer()

    features = matching_features()

    if invalid_value is None:
        features.pop("sender_tx_count_1h")
    else:
        features["sender_tx_count_1h"] = invalid_value

    assert scorer.check(
        make_event(1),
        context_for(features),
    ) == []


def test_disabled_rule():
    config = load_rules_config().model_dump()

    config["feature_rules"][
        "F01_NEW_COUNTERPARTY_BURST"
    ]["enabled"] = False

    scorer = FeatureRuleScorer(
        RulesConfig.model_validate(config)
    )

    hits = scorer.check(
        make_event(1),
        context_for(matching_features()),
    )

    assert [hit.rule_id for hit in hits] == [
        "F02_HIGH_PASS_THROUGH"
    ]


def test_ground_truth_feature_rejected():
    config = load_rules_config().model_dump()

    config["feature_rules"][
        "F01_NEW_COUNTERPARTY_BURST"
    ]["conditions"][0]["feature"] = "is_laundering"

    with pytest.raises(
        ValueError,
        match="prohibited",
    ):
        FeatureRuleScorer(
            RulesConfig.model_validate(config)
        )


def test_mismatched_transaction_ids():
    scorer = FeatureRuleScorer()

    with pytest.raises(
        ValueError,
        match="IDs differ",
    ):
        scorer.check(
            make_event(1),
            context_for(
                matching_features(),
                transaction_id=2,
            ),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"operator": "invalid"},
        {"threshold": float("nan")},
    ],
)
def test_invalid_rule_condition(changes):
    condition = {
        "feature": "sender_tx_count_1h",
        "operator": "gte",
        "threshold": 10,
    }

    condition.update(changes)

    with pytest.raises(ValidationError):
        RuleCondition.model_validate(condition)
