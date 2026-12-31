from bisect import bisect_left, insort
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path


def clean_time(t: str) -> str:
    """All times are UTC. One written form is needed, because times are compared as text."""
    return t.replace(" ", "T").removesuffix("Z").removesuffix("+00:00")


@dataclass(frozen=True, order=True)
class Edge:
    timestamp: str  # ISO format, so text order is time order
    src: str
    dst: str
    amount_paid: float
    transaction_id: int = 0
    currency: str = ""


class TemporalGraphStore:
    """In-memory edges per account. Call add_events only after a batch has been scored."""

    def __init__(self, max_age_days: int | None = None):
        self.outgoing: dict = defaultdict(list)
        self.incoming: dict = defaultdict(list)
        self.max_age_days = max_age_days

    def add_events(self, events) -> None:
        for e in events:
            edge = Edge(clean_time(e.timestamp), e.sender_id, e.receiver_id, float(e.amount_paid), e.transaction_id,
                        getattr(e, "payment_currency", ""))
            for store, account in ((self.outgoing, edge.src), (self.incoming, edge.dst)):
                insort(store[account], edge)
                if self.max_age_days is not None:
                    newest = datetime.fromisoformat(store[account][-1].timestamp)
                    limit = (newest - timedelta(days=self.max_age_days)).isoformat()
                    del store[account][: bisect_left(store[account], limit, key=lambda x: x.timestamp)]

    def edges_before(self, account: str, t: str, lookback_days: int, limit: int) -> list:
        """Most recent edges strictly before t, newest first."""
        t = clean_time(t)
        start = (datetime.fromisoformat(t) - timedelta(days=lookback_days)).isoformat()
        found = []
        for store in (self.outgoing, self.incoming):
            edges = store.get(account, [])
            low = bisect_left(edges, start, key=lambda x: x.timestamp)
            high = bisect_left(edges, t, key=lambda x: x.timestamp)
            found += edges[max(low, high - limit):high]
        return sorted(set(found), key=lambda e: (e.timestamp, e.amount_paid, e.src, e.dst), reverse=True)[:limit]

    def bulk_load(self, parquet: Path, up_to: str) -> int:
        """Warm start from history strictly before up_to."""
        import polars as pl

        df = pl.read_parquet(parquet, columns=["transaction_id", "timestamp", "sender_id", "receiver_id", "amount_paid"])
        count = 0
        for r in df.iter_rows(named=True):
            when = r["timestamp"] if isinstance(r["timestamp"], str) else r["timestamp"].isoformat()
            when = clean_time(when)
            if when < clean_time(up_to):
                edge = Edge(when, r["sender_id"], r["receiver_id"], float(r["amount_paid"]), r["transaction_id"])
                self.outgoing[edge.src].append(edge)
                self.incoming[edge.dst].append(edge)
                count += 1
        for store in (self.outgoing, self.incoming):
            for edges in store.values():
                edges.sort()
        return count
