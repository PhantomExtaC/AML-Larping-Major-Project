from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

import polars as pl

from backend.core.schemas import TransactionEvent


IBM_EVENT_COLUMNS = (
    "transaction_id",
    "timestamp",
    "from_bank",
    "from_account",
    "sender_id",
    "to_bank",
    "to_account",
    "receiver_id",
    "amount_paid",
    "amount_paid_log",
    "payment_currency",
    "amount_received",
    "amount_received_log",
    "receiving_currency",
    "same_currency_amount_delta",
    "payment_format",
    "is_cross_bank",
    "is_currency_conversion",
    "is_self_transfer",
    "hour",
    "day_of_week",
    "day_of_month",
)


@runtime_checkable
class EventSource(Protocol):
    """Common interface for chronological transaction sources."""

    def __iter__(self) -> Iterator[TransactionEvent]:
        ...


def _timestamp_text(value: datetime) -> str:
    """Convert IBM timestamps to the UTC event contract."""

    if not isinstance(value, datetime):
        raise ValueError("Invalid transaction timestamp.")

    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    else:
        value = value.astimezone(UTC)

    if value.microsecond:
        raise ValueError(
            "Sub-second timestamps are unsupported by the event contract."
        )

    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


class IbmReplaySource:
    """Replay IBM transactions without exposing offline labels or features."""

    def __init__(
        self,
        parquet_path: str | Path,
        max_events: int | None = None,
    ):
        if max_events is not None and max_events < 0:
            raise ValueError("max_events must be non-negative.")

        self.parquet_path = Path(parquet_path)
        self.max_events = max_events

    def __iter__(self) -> Iterator[TransactionEvent]:
        if not self.parquet_path.exists():
            raise FileNotFoundError(self.parquet_path)

        query = (
            pl.scan_parquet(self.parquet_path)
            .select(list(IBM_EVENT_COLUMNS))
            .sort(["timestamp", "transaction_id"])
        )

        if self.max_events is not None:
            query = query.head(self.max_events)

        frame = query.collect(engine="streaming")

        for row in frame.iter_rows(named=True):
            expected_sender = (
                f"{row['from_bank']}::{row['from_account']}"
            )

            expected_receiver = (
                f"{row['to_bank']}::{row['to_account']}"
            )

            if row["sender_id"] != expected_sender:
                raise ValueError("Invalid IBM sender account ID.")

            if row["receiver_id"] != expected_receiver:
                raise ValueError("Invalid IBM receiver account ID.")

            row["timestamp"] = _timestamp_text(row["timestamp"])

            yield TransactionEvent(
                event_id=f"evt_{row['transaction_id']}",
                **row,
            )
