from datetime import datetime
from math import log1p

import polars as pl
import pytest

from backend.services.pipeline.sources import EventSource, IbmReplaySource


def make_row(transaction_id, timestamp):
    return {
        "transaction_id": transaction_id,
        "timestamp": timestamp,
        "from_bank": "b1",
        "from_account": "a1",
        "sender_id": "b1::a1",
        "to_bank": "b2",
        "to_account": "a2",
        "receiver_id": "b2::a2",
        "amount_paid": 100.0,
        "amount_paid_log": log1p(100.0),
        "payment_currency": "US Dollar",
        "amount_received": 100.0,
        "amount_received_log": log1p(100.0),
        "receiving_currency": "US Dollar",
        "same_currency_amount_delta": 0.0,
        "payment_format": "Wire",
        "is_cross_bank": 1,
        "is_currency_conversion": 0,
        "is_self_transfer": 0,
        "hour": 12,
        "day_of_week": 3,
        "day_of_month": 1,
        "is_laundering": 1,
        "sender_prior_activity_count": 999,
    }


@pytest.fixture
def replay_file(tmp_path):
    path = tmp_path / "transactions.parquet"

    earlier = datetime(2022, 9, 1, 12, 0)
    later = datetime(2022, 9, 1, 12, 1)

    rows = [
        make_row(3, later),
        make_row(2, earlier),
        make_row(1, earlier),
    ]

    pl.DataFrame(rows).write_parquet(path)

    return path


def test_ibm_source_follows_protocol(replay_file):
    source = IbmReplaySource(replay_file)

    assert isinstance(source, EventSource)


def test_ibm_source_chronological_order(replay_file):
    events = list(IbmReplaySource(replay_file))

    assert [event.transaction_id for event in events] == [1, 2, 3]

    assert events[0].timestamp == "2022-09-01T12:00:00Z"
    assert events[0].timestamp == events[1].timestamp


def test_ibm_source_truth_isolation(replay_file):
    events = list(IbmReplaySource(replay_file))

    for event in events:
        data = event.model_dump()

        assert "is_laundering" not in data
        assert "sender_prior_activity_count" not in data
        assert event.sim_metadata is None

        assert event.sender_id == "b1::a1"
        assert event.receiver_id == "b2::a2"


def test_ibm_source_event_limit(replay_file):
    events = list(IbmReplaySource(replay_file, max_events=2))

    assert len(events) == 2
    assert [event.transaction_id for event in events] == [1, 2]


def test_missing_replay_file(tmp_path):
    source = IbmReplaySource(tmp_path / "missing.parquet")

    with pytest.raises(FileNotFoundError):
        list(source)


def test_invalid_sender_id_rejected(tmp_path):
    path = tmp_path / "invalid.parquet"

    row = make_row(1, datetime(2022, 9, 1, 12, 0))
    row["sender_id"] = "b1-a1"

    pl.DataFrame([row]).write_parquet(path)

    with pytest.raises(ValueError, match="sender account ID"):
        list(IbmReplaySource(path))
