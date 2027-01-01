import math
from collections import Counter, deque
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime

from backend.core.schemas import TransactionEvent


def timestamp_seconds(value: str) -> float:
    timestamp = datetime.fromisoformat(value)

    if timestamp.tzinfo is None:
        raise ValueError(
            "A timezone-aware timestamp is required."
        )

    return timestamp.timestamp()


@dataclass(frozen=True, slots=True)
class Edge:
    timestamp: float
    source: str
    destination: str
    currency: str
    amount_received: float


class RollingEdgeWindow:
    """Maintain recent edges and constant-time account lookups."""

    def __init__(self, seconds: int):
        self.seconds = seconds

        self._edges: deque[Edge] = deque()

        self._incoming: dict[str, Counter[str]] = {}
        self._outgoing: dict[str, Counter[str]] = {}

        self._amounts: dict[
            tuple[str, str],
            tuple[int, float],
        ] = {}

    @staticmethod
    def _increment(
        index: dict[str, Counter[str]],
        account: str,
        peer: str,
    ) -> None:
        index.setdefault(account, Counter())[peer] += 1

    @staticmethod
    def _decrement(
        index: dict[str, Counter[str]],
        account: str,
        peer: str,
    ) -> None:
        counts = index[account]

        counts[peer] -= 1

        if counts[peer] == 0:
            del counts[peer]

        if not counts:
            del index[account]

    def add(self, edge: Edge) -> None:
        self._edges.append(edge)

        self._increment(
            self._outgoing,
            edge.source,
            edge.destination,
        )

        self._increment(
            self._incoming,
            edge.destination,
            edge.source,
        )

        if edge.amount_received > 0:
            key = (edge.destination, edge.currency)

            count, total = self._amounts.get(
                key,
                (0, 0.0),
            )

            self._amounts[key] = (
                count + 1,
                total + edge.amount_received,
            )

    def prune(self, current_timestamp: float) -> None:
        cutoff = current_timestamp - self.seconds

        while (
            self._edges
            and self._edges[0].timestamp < cutoff
        ):
            edge = self._edges.popleft()

            self._decrement(
                self._outgoing,
                edge.source,
                edge.destination,
            )

            self._decrement(
                self._incoming,
                edge.destination,
                edge.source,
            )

            if edge.amount_received > 0:
                key = (edge.destination, edge.currency)

                count, total = self._amounts[key]

                if count == 1:
                    del self._amounts[key]
                else:
                    self._amounts[key] = (
                        count - 1,
                        max(
                            0.0,
                            total - edge.amount_received,
                        ),
                    )

    def incoming_unique(self, account: str) -> int:
        return len(self._incoming.get(account, {}))

    def outgoing_unique(self, account: str) -> int:
        return len(self._outgoing.get(account, {}))

    def pair_count(
        self,
        source: str,
        destination: str,
    ) -> int:
        return self._outgoing.get(
            source,
            {},
        ).get(destination, 0)

    def incoming_amount(
        self,
        account: str,
        currency: str,
    ) -> float:
        return self._amounts.get(
            (account, currency),
            (0, 0.0),
        )[1]

    @property
    def edge_count(self) -> int:
        return len(self._edges)


class TemporalRuleIndex:
    """Independent, label-free graph state for A6 rules."""

    def __init__(
        self,
        windows: Collection[int],
    ):
        if not windows or any(
            type(seconds) is not int or seconds <= 0
            for seconds in windows
        ):
            raise ValueError(
                "Window durations must be positive integers."
            )

        self._windows = {
            seconds: RollingEdgeWindow(seconds)
            for seconds in sorted(set(windows))
        }

        self._last_activity: dict[str, float] = {}

        self._prepared_timestamp: float | None = None
        self._last_committed_timestamp: float | None = None

    def begin_batch(self, timestamp: str) -> None:
        if self._prepared_timestamp is not None:
            raise RuntimeError(
                "The previous batch has not been committed."
            )

        current = timestamp_seconds(timestamp)

        if (
            self._last_committed_timestamp is not None
            and current <= self._last_committed_timestamp
        ):
            raise ValueError(
                "Batch timestamps must be strictly increasing."
            )

        for window in self._windows.values():
            window.prune(current)

        self._prepared_timestamp = current

    def require_timestamp(self, timestamp: str) -> None:
        if self._prepared_timestamp is None:
            raise RuntimeError(
                "Begin a timestamp batch before querying."
            )

        if (
            timestamp_seconds(timestamp)
            != self._prepared_timestamp
        ):
            raise ValueError(
                "Event timestamp differs from the active batch."
            )

    def window(self, seconds: int) -> RollingEdgeWindow:
        if self._prepared_timestamp is None:
            raise RuntimeError(
                "Begin a timestamp batch before querying."
            )

        return self._windows[seconds]

    def activity_age_seconds(
        self,
        account: str,
    ) -> float | None:
        if self._prepared_timestamp is None:
            raise RuntimeError(
                "Begin a timestamp batch before querying."
            )

        previous = self._last_activity.get(account)

        if previous is None:
            return None

        return self._prepared_timestamp - previous

    def commit_batch(
        self,
        events: Sequence[TransactionEvent],
    ) -> None:
        current = self._prepared_timestamp

        if current is None:
            raise RuntimeError(
                "Begin a timestamp batch before committing."
            )

        if not events:
            raise ValueError(
                "Cannot commit an empty batch."
            )

        # Validate the batch before changing any state.
        for event in events:
            self.require_timestamp(event.timestamp)

        transaction_ids = {
            event.transaction_id
            for event in events
        }

        if len(transaction_ids) != len(events):
            raise ValueError(
                "Duplicate transaction ID in batch."
            )

        for event in events:
            self._last_activity[event.sender_id] = current
            self._last_activity[event.receiver_id] = current

            # Self-transfers do not create counterparty edges.
            if event.sender_id == event.receiver_id:
                continue

            amount = event.amount_received

            if not math.isfinite(amount) or amount <= 0:
                amount = 0.0

            edge = Edge(
                timestamp=current,
                source=event.sender_id,
                destination=event.receiver_id,
                currency=event.receiving_currency,
                amount_received=amount,
            )

            for window in self._windows.values():
                window.add(edge)

        self._last_committed_timestamp = current
        self._prepared_timestamp = None
