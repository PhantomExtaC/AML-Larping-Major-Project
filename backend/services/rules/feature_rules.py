import math
from numbers import Real

from backend.core.schemas import TransactionEvent
from backend.services.features.feature_contract import FeatureContract
from backend.services.rules.base import RuleContext, RuleHit
from backend.services.rules.config import (
    RuleCondition,
    RulesConfig,
    load_rules_config,
)


def matches(
    value: float,
    condition: RuleCondition,
) -> bool:
    if condition.operator == "gte":
        return value >= condition.threshold

    if condition.operator == "lte":
        return value <= condition.threshold

    if condition.operator == "eq":
        return value == condition.threshold

    raise ValueError("Unsupported rule operator.")


class FeatureRuleScorer:
    """Evaluate configured rules against frozen online features."""

    def __init__(
        self,
        config: RulesConfig | None = None,
    ):
        self.config = config or load_rules_config()

        allowed_features = set(
            FeatureContract().numeric_features
        )

        for rule in self.config.feature_rules.values():
            for condition in rule.conditions:
                if condition.feature not in allowed_features:
                    raise ValueError(
                        "Unknown or prohibited rule feature: "
                        f"{condition.feature}"
                    )

    def check(
        self,
        event: TransactionEvent,
        context: RuleContext,
    ) -> list[RuleHit]:
        row = context.feature_row

        if event.transaction_id != row.transaction_id:
            raise ValueError(
                "Transaction and feature row IDs differ."
            )

        hits = []

        for rule_id, rule in sorted(
            self.config.feature_rules.items()
        ):
            if not rule.enabled:
                continue

            evidence: dict[str, float | str] = {
                "subject_account": (
                    event.sender_id
                    if rule.subject == "sender"
                    else event.receiver_id
                )
            }

            matched = True

            for condition in rule.conditions:
                raw_value = row.features.get(
                    condition.feature
                )

                if (
                    isinstance(raw_value, bool)
                    or not isinstance(raw_value, Real)
                ):
                    matched = False
                    break

                value = float(raw_value)

                if not math.isfinite(value):
                    matched = False
                    break

                if not matches(value, condition):
                    matched = False
                    break

                evidence[condition.feature] = value

            if matched:
                hits.append(
                    RuleHit(
                        rule_id=rule_id,
                        evidence=evidence,
                        family="feature",
                        typology=rule.typology,
                    )
                )

        return hits
