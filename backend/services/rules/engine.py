from collections.abc import Collection, Sequence

from backend.core.schemas import (
    FeatureRow,
    TransactionEvent,
)
from backend.services.rules.base import (
    RuleContext,
    RuleHit,
)
from backend.services.rules.config import (
    RulesConfig,
    load_rules_config,
)
from backend.services.rules.feature_rules import FeatureRuleScorer
from backend.services.rules.graph_rules import GraphRuleScorer


class RuleEngine:
    """Combine feature and graph rules with timestamp isolation."""

    def __init__(
        self,
        config: RulesConfig | None = None,
    ):
        self.config = config or load_rules_config()

        self.feature_scorer = FeatureRuleScorer(
            self.config
        )

        self.graph_scorer = GraphRuleScorer(
            self.config
        )

    def process_batch(
        self,
        events: Sequence[TransactionEvent],
        features: Sequence[FeatureRow],
        warmup_ids: Collection[int] = (),
    ) -> dict[int, list[RuleHit]]:
        event_ids = [
            event.transaction_id
            for event in events
        ]

        feature_ids = [
            row.transaction_id
            for row in features
        ]

        if event_ids != feature_ids:
            raise ValueError(
                "Rule engine feature alignment failed."
            )

        if len(set(event_ids)) != len(event_ids):
            raise ValueError(
                "Duplicate transaction ID in rule batch."
            )

        if not events:
            return {}

        timestamp = events[0].timestamp

        if any(
            event.timestamp != timestamp
            for event in events
        ):
            raise ValueError(
                "Rule batch must have identical timestamps."
            )

        self.graph_scorer.begin_batch(timestamp)

        results = {}

        for event, row in zip(events, features):
            if event.transaction_id in warmup_ids:
                continue

            context = RuleContext(row)

            feature_hits = self.feature_scorer.check(
                event,
                context,
            )

            graph_hits = self.graph_scorer.check(
                event,
                context,
            )

            results[event.transaction_id] = (
                feature_hits + graph_hits
            )

        # Include warm-up events in future graph state,
        # but never produce rule alerts for warm-up events.
        self.graph_scorer.commit_batch(events)

        return results

    def graph_triggered(
        self,
        hits: Collection[RuleHit],
    ) -> bool:
        return (
            self.config.graph_escalation_enabled
            and any(
                hit.family == "graph"
                for hit in hits
            )
        )
