import json
import math
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable
from urllib.parse import quote

import httpx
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

# Verified against fixtures/styx/currency_and_format_map.json.
STYX_CURRENCIES = {
    "AUD": ("Australian Dollar", 2),
    "BTC": ("Bitcoin", 8),
    "BRL": ("Brazil Real", 2),
    "CAD": ("Canadian Dollar", 2),
    "EUR": ("Euro", 2),
    "MXN": ("Mexican Peso", 2),
    "RUB": ("Ruble", 2),
    "INR": ("Rupee", 2),
    "SAR": ("Saudi Riyal", 2),
    "ILS": ("Shekel", 2),
    "CHF": ("Swiss Franc", 2),
    "GBP": ("UK Pound", 2),
    "USD": ("US Dollar", 2),
    "JPY": ("Yen", 2),
    "CNY": ("Yuan", 2),
}

STYX_PAYMENT_FORMATS = {
    "ACH",
    "Bitcoin",
    "Cash",
    "Cheque",
    "Credit Card",
    "Reinvestment",
    "Wire",
}

STYX_DTO_FIELDS = {
    "transaction_id",
    "timestamp_epoch",
    "source_bank",
    "source_account",
    "destination_bank",
    "destination_account",
    "amount_sent",
    "amount_received",
    "payment_format",
}


def _styx_id(value, prefix: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Expected a string {prefix} identifier.")

    expected_prefix = f"{prefix}-"

    if not value.startswith(expected_prefix):
        raise ValueError(f"Invalid Styx {prefix} identifier.")

    number = value[len(expected_prefix):]

    if not number.isascii() or not number.isdigit():
        raise ValueError(f"Invalid Styx {prefix} identifier.")

    return value


def _styx_money(money: dict) -> tuple[float, str]:
    if not isinstance(money, dict):
        raise ValueError("Invalid Styx money object.")

    if set(money) != {"minor_units", "currency"}:
        raise ValueError("Unexpected Styx money fields.")

    minor_units = money["minor_units"]
    currency = money["currency"]

    if not isinstance(currency, str) or currency not in STYX_CURRENCIES:
        raise ValueError(f"Unsupported Styx currency: {currency}")

    if type(minor_units) is not int or minor_units < 0:
        raise ValueError("Invalid Styx minor-unit amount.")

    currency_name, exponent = STYX_CURRENCIES[currency]

    return minor_units / (10 ** exponent), currency_name


class StyxEventSource:
    """Convert real Styx TransactionDto records into AML events."""

    def __init__(self, records: Iterable[dict]):
        self.records = records

    @staticmethod
    def adapt(record: dict) -> TransactionEvent:
        if not isinstance(record, dict):
            raise ValueError("Expected a Styx transaction object.")

        if set(record) != STYX_DTO_FIELDS:
            raise ValueError("Unexpected Styx transaction fields.")

        display_id = _styx_id(record["transaction_id"], "TX")
        transaction_id = int(display_id[3:])

        epoch = record["timestamp_epoch"]

        if type(epoch) is not int:
            raise ValueError("Invalid Styx timestamp.")

        timestamp = datetime.fromtimestamp(epoch, tz=UTC)

        from_bank = _styx_id(record["source_bank"], "BNK")
        from_account = _styx_id(record["source_account"], "ACC")

        to_bank = _styx_id(record["destination_bank"], "BNK")
        to_account = _styx_id(record["destination_account"], "ACC")

        sender_id = f"{from_bank}::{from_account}"
        receiver_id = f"{to_bank}::{to_account}"

        amount_paid, payment_currency = _styx_money(
            record["amount_sent"]
        )

        amount_received, receiving_currency = _styx_money(
            record["amount_received"]
        )

        payment_format = record["payment_format"]

        if (
            not isinstance(payment_format, str)
            or payment_format not in STYX_PAYMENT_FORMATS
        ):
            raise ValueError(
                f"Unsupported payment format: {payment_format}"
            )

        same_currency = payment_currency == receiving_currency

        return TransactionEvent(
            event_id=f"evt_{transaction_id}",
            transaction_id=transaction_id,
            timestamp=_timestamp_text(timestamp),
            from_bank=from_bank,
            from_account=from_account,
            sender_id=sender_id,
            to_bank=to_bank,
            to_account=to_account,
            receiver_id=receiver_id,
            amount_paid=amount_paid,
            amount_paid_log=math.log1p(amount_paid),
            payment_currency=payment_currency,
            amount_received=amount_received,
            amount_received_log=math.log1p(amount_received),
            receiving_currency=receiving_currency,
            same_currency_amount_delta=(
                amount_paid - amount_received
                if same_currency
                else None
            ),
            payment_format=payment_format,
            is_cross_bank=int(from_bank != to_bank),
            is_currency_conversion=int(not same_currency),
            is_self_transfer=int(sender_id == receiver_id),
            hour=timestamp.hour,
            day_of_week=timestamp.weekday(),
            day_of_month=timestamp.day,
            sim_metadata=None,
        )

    def __iter__(self) -> Iterator[TransactionEvent]:
        previous_timestamp = None

        for record in self.records:
            event = self.adapt(record)

            if (
                previous_timestamp is not None
                and event.timestamp < previous_timestamp
            ):
                raise ValueError("Styx events are out of order.")

            previous_timestamp = event.timestamp

            yield event

STYX_EXPORT_COLUMNS = (
    "transaction_id",
    "timestamp_epoch",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received_minor",
    "currency_received",
    "amount_sent_minor",
    "currency_sent",
    "payment_format",
)


def _export_display_id(value, prefix: str) -> str:
    """Normalize stored identifiers to Styx display identifiers."""

    if isinstance(value, str) and value.startswith(f"{prefix}-"):
        return _styx_id(value, prefix)

    if isinstance(value, str):
        if not value.isascii() or not value.isdigit():
            raise ValueError("Invalid exported Styx identifier.")

        value = int(value)

    if type(value) is not int or value < 0:
        raise ValueError("Invalid exported Styx identifier.")

    widths = {
        "TX": 12,
        "BNK": 6,
        "ACC": 8,
    }

    return f"{prefix}-{value:0{widths[prefix]}d}"


class FileReplaySource:
    """Read authentic Styx Parquet exports without reading truth."""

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

        frame = pl.read_parquet(
            self.parquet_path,
            columns=list(STYX_EXPORT_COLUMNS),
        )

        events = []

        for row in frame.iter_rows(named=True):
            record = {
                "transaction_id": _export_display_id(
                    row["transaction_id"], "TX"
                ),
                "timestamp_epoch": row["timestamp_epoch"],
                "source_bank": _export_display_id(
                    row["from_bank"], "BNK"
                ),
                "source_account": _export_display_id(
                    row["from_account"], "ACC"
                ),
                "destination_bank": _export_display_id(
                    row["to_bank"], "BNK"
                ),
                "destination_account": _export_display_id(
                    row["to_account"], "ACC"
                ),
                "amount_sent": {
                    "minor_units": row["amount_sent_minor"],
                    "currency": row["currency_sent"],
                },
                "amount_received": {
                    "minor_units": row["amount_received_minor"],
                    "currency": row["currency_received"],
                },
                "payment_format": row["payment_format"],
            }

            events.append(StyxEventSource.adapt(record))

        events.sort(
            key=lambda event: (
                event.timestamp,
                event.transaction_id,
            )
        )

        yield from events[:self.max_events]

def _sse_frames(lines: Iterable[str]):
    """Parse complete SSE frames, retaining frame-local IDs."""

    event_type = "message"
    frame_id = None
    data_lines = []

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")

        if not line:
            if data_lines:
                yield event_type, frame_id, "\n".join(data_lines)

            event_type = "message"
            frame_id = None
            data_lines = []

            continue

        if line.startswith(":"):
            continue

        field, _, value = line.partition(":")

        if value.startswith(" "):
            value = value[1:]

        if field == "event":
            event_type = value

        elif field == "id" and "\x00" not in value:
            frame_id = value

        elif field == "data":
            data_lines.append(value)


class StyxSseSource:
    """Read the real Styx model-facing transaction SSE endpoint."""

    def __init__(
        self,
        simulation_id: str,
        base_url: str = "http://127.0.0.1:8080",
        framing: str = "batch",
        last_event_id: str | None = None,
        client: httpx.Client | None = None,
    ):
        if framing not in {"batch", "single"}:
            raise ValueError("Invalid Styx SSE framing.")

        self.simulation_id = simulation_id
        self.base_url = base_url.rstrip("/")
        self.framing = framing
        self.last_event_id = last_event_id
        self.client = client

    def iter_lines(
        self,
        lines: Iterable[str],
    ) -> Iterator[TransactionEvent]:
        previous_timestamp = None

        for event_type, frame_id, data in _sse_frames(lines):
            if event_type == "stream_lagged":
                raise RuntimeError(
                    "Styx stream lagged. Resume from the last saved cursor."
                )

            if event_type in {"research_tx", "research_batch"}:
                raise ValueError(
                    "Research truth must not enter the scoring stream."
                )

            if event_type not in {"tx", "tx_batch"}:
                continue

            payload = json.loads(data)

            if event_type == "tx":
                records = [payload["transaction"]]

            else:
                records = payload["transactions"]

                if not isinstance(records, list):
                    raise ValueError("Invalid Styx transaction batch.")

            for record in records:
                event = StyxEventSource.adapt(record)

                if (
                    previous_timestamp is not None
                    and event.timestamp < previous_timestamp
                ):
                    raise ValueError("Styx SSE events are out of order.")

                previous_timestamp = event.timestamp

                yield event

            # Update only after the entire frame has been consumed.
            # Non-final batch chunks and heartbeats omit their IDs.
            if frame_id:
                self.last_event_id = frame_id

    def _stream(
        self,
        client: httpx.Client,
    ) -> Iterator[TransactionEvent]:
        simulation_id = quote(self.simulation_id, safe="")

        url = (
            f"{self.base_url}/api/v1/simulations/"
            f"{simulation_id}/stream/transactions"
        )

        headers = {
            "Accept": "text/event-stream",
        }

        if self.last_event_id:
            headers["Last-Event-ID"] = self.last_event_id

        with client.stream(
            "GET",
            url,
            headers=headers,
            params={"framing": self.framing},
        ) as response:
            response.raise_for_status()

            yield from self.iter_lines(response.iter_lines())

    def __iter__(self) -> Iterator[TransactionEvent]:
        if self.client is not None:
            yield from self._stream(self.client)
        else:
            timeout = httpx.Timeout(30.0, read=60.0)

            with httpx.Client(timeout=timeout) as client:
                yield from self._stream(client)