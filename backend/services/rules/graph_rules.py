import math
from collections.abc import Sequence

from backend.core.schemas import TransactionEvent
from backend.services.rules.base import RuleContext, RuleHit
from backend.services.rules.config import (
    RulesConfig,
    load_rules_config,
)
from backend.services.rules.temporal_index import TemporalRuleIndex


class GraphRuleScorer:
    """Evaluate cheap graph indicators against prior stream state."""

    def __init__(
        self,
        config: RulesConfig | None = None,
    ):
        self.config = config or load_rules_config()
        self.rules = self.config.graph_rules

        self.index = TemporalRuleIndex({
            self.rules.fan_in.window_seconds,
            self.rules.fan_out.window_seconds,
            self.rules.rapid_pass_through.window_seconds,
            self.rules.repeated_reciprocal.window_seconds,
        })

    def begin_batch(self, timestamp: str) -> None:
        self.index.begin_batch(timestamp)

    def commit_batch(
        self,
        events: Sequence[TransactionEvent],
    ) -> None:
        self.index.commit_batch(events)

    def _fan_in(
        self,
        event: TransactionEvent,
    ) -> RuleHit | None:
        rule = self.rules.fan_in

        if not rule.enabled:
            return None

        window = self.index.window(rule.window_seconds)

        previous = window.incoming_unique(
            event.receiver_id
        )

        new_peer = (
            window.pair_count(
                event.sender_id,
                event.receiver_id,
            ) == 0
        )

        count = previous + int(new_peer)

        if count < rule.min_unique_accounts:
            return None

        return RuleHit(
            rule_id="G01_FAN_IN",
            family="graph",
            typology="fan-in",
            evidence={
                "subject_account": event.receiver_id,
                "prior_unique_senders": float(previous),
                "unique_senders_with_current": float(count),
                "window_seconds": float(rule.window_seconds),
            },
        )

    def _fan_out(
        self,
        event: TransactionEvent,
    ) -> RuleHit | None:
        rule = self.rules.fan_out

        if not rule.enabled:
            return None

        window = self.index.window(rule.window_seconds)

        previous = window.outgoing_unique(
            event.sender_id
        )

        new_peer = (
            window.pair_count(
                event.sender_id,
                event.receiver_id,
            ) == 0
        )

        count = previous + int(new_peer)

        if count < rule.min_unique_accounts:
            return None

        return RuleHit(
            rule_id="G02_FAN_OUT",
            family="graph",
            typology="fan-out",
            evidence={
                "subject_account": event.sender_id,
                "prior_unique_receivers": float(previous),
                "unique_receivers_with_current": float(count),
                "window_seconds": float(rule.window_seconds),
            },
        )

    def _rapid_pass_through(
        self,
        event: TransactionEvent,
    ) -> RuleHit | None:
        rule = self.rules.rapid_pass_through

        if not rule.enabled:
            return None

        window = self.index.window(rule.window_seconds)

        incoming = window.incoming_amount(
            event.sender_id,
            event.payment_currency,
        )

        outgoing = event.amount_paid

        if (
            incoming <= 0
            or not math.isfinite(incoming)
            or not math.isfinite(outgoing)
            or outgoing <= 0
        ):
            return None

        ratio = outgoing / incoming

        if not rule.min_ratio <= ratio <= rule.max_ratio:
            return None

        return RuleHit(
            rule_id="G03_RAPID_PASS_THROUGH",
            family="graph",
            typology="gather-scatter",
            evidence={
                "subject_account": event.sender_id,
                "currency": event.payment_currency,
                "prior_incoming_amount": incoming,
                "current_outgoing_amount": outgoing,
                "outgoing_incoming_ratio": ratio,
                "window_seconds": float(rule.window_seconds),
            },
        )

    def _dormant_reactivation(
        self,
        event: TransactionEvent,
    ) -> RuleHit | None:
        rule = self.rules.dormant_reactivation

        if not rule.enabled:
            return None

        age = self.index.activity_age_seconds(
            event.sender_id
        )

        if age is None or age < rule.min_idle_seconds:
            return None

        return RuleHit(
            rule_id="G04_DORMANT_REACTIVATION",
            family="graph",
            evidence={
                "subject_account": event.sender_id,
                "previous_activity_age_seconds": age,
            },
        )

    def _repeated_reciprocal(
        self,
        event: TransactionEvent,
    ) -> RuleHit | None:
        rule = self.rules.repeated_reciprocal

        if not rule.enabled:
            return None

        window = self.index.window(rule.window_seconds)

        forward = window.pair_count(
            event.sender_id,
            event.receiver_id,
        )

        reverse = window.pair_count(
            event.receiver_id,
            event.sender_id,
        )

        if (
            forward + 1 < rule.min_reciprocal_pairs
            or reverse < rule.min_reciprocal_pairs
        ):
            return None

        return RuleHit(
            rule_id="G05_REPEATED_RECIPROCAL",
            family="graph",
            typology="cycle",
            evidence={
                "subject_account": event.sender_id,
                "counterparty": event.receiver_id,
                "prior_forward_count": float(forward),
                "prior_reverse_count": float(reverse),
                "window_seconds": float(rule.window_seconds),
            },
        )

    def check(
        self,
        event: TransactionEvent,
        context: RuleContext,
    ) -> list[RuleHit]:
        if (
            event.transaction_id
            != context.feature_row.transaction_id
        ):
            raise ValueError(
                "Transaction and feature row IDs differ."
            )

        self.index.require_timestamp(event.timestamp)

        if event.sender_id == event.receiver_id:
            return []

        candidates = (
            self._fan_in(event),
            self._fan_out(event),
            self._rapid_pass_through(event),
            self._dormant_reactivation(event),
            self._repeated_reciprocal(event),
        )

        return [
            hit for hit in candidates
            if hit is not None
        ]
