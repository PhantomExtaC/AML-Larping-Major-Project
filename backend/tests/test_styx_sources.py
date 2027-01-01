import json
from pathlib import Path

import httpx
import pytest

from backend.services.pipeline.sources import (
    EventSource,
    FileReplaySource,
    StyxEventSource,
    StyxSseSource,
    STYX_CURRENCIES,
    STYX_PAYMENT_FORMATS,
)


FIXTURES = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "styx"
)

CAPTURES = FIXTURES / "sse_capture_v1"

PARQUET = (
    FIXTURES
    / "styx_sample_v0"
    / "transactions.parquet"
)

FINAL_CURSOR = "sim_000001_02cccb19:6"


def capture_lines(framing):
    return (
        CAPTURES / f"transactions_{framing}.sse"
    ).read_text(encoding="utf-8-sig").splitlines()


@pytest.fixture
def first_record():
    content = (
        CAPTURES / "transactions_single.sse"
    ).read_text(encoding="utf-8-sig")

    for frame in content.split("\n\n"):
        lines = frame.splitlines()

        if "event: tx" not in lines:
            continue

        data = "\n".join(
            line[5:].lstrip()
            for line in lines
            if line.startswith("data:")
        )

        return json.loads(data)["transaction"]

    raise AssertionError("No transaction found.")


def assert_no_truth(events):
    for event in events:
        data = event.model_dump()

        assert "is_fraud" not in data
        assert "is_laundering" not in data
        assert "scenario_id" not in data
        assert event.sim_metadata is None


def test_official_currency_and_format_mapping():
    mapping = json.loads(
        (FIXTURES / "currency_and_format_map.json").read_text(
            encoding="utf-8"
        )
    )["adapter_toml"]

    expected = {
        spec["code"]: (name, spec["exponent"])
        for name, spec in mapping["currencies"].items()
    }

    assert STYX_CURRENCIES == expected

    assert STYX_PAYMENT_FORMATS == set(
        mapping["payment_formats"].values()
    )


def test_real_styx_parquet_replay():
    source = FileReplaySource(PARQUET)

    assert isinstance(source, EventSource)

    events = list(source)

    assert len(events) == 10365

    assert all(
        a.timestamp <= b.timestamp
        for a, b in zip(events, events[1:])
    )

    assert all(
        e.sender_id == f"{e.from_bank}::{e.from_account}"
        for e in events
    )

    assert all(
        e.receiver_id == f"{e.to_bank}::{e.to_account}"
        for e in events
    )

    currencies = {
        currency
        for event in events
        for currency in (
            event.payment_currency,
            event.receiving_currency,
        )
    }

    assert len(currencies) == 15
    assert len({e.payment_format for e in events}) == 7

    assert_no_truth(events)


def test_file_replay_limit():
    events = list(FileReplaySource(PARQUET, max_events=10))

    assert len(events) == 10


def test_real_single_and_batch_captures():
    single = StyxSseSource(
        "offline-fixture",
        framing="single",
    )

    batch = StyxSseSource(
        "offline-fixture",
        framing="batch",
    )

    assert isinstance(single, EventSource)
    assert isinstance(batch, EventSource)

    single_events = list(
        single.iter_lines(capture_lines("single"))
    )

    batch_events = list(
        batch.iter_lines(capture_lines("batch"))
    )

    assert len(single_events) == 1059
    assert len(batch_events) == 1059

    assert single_events == batch_events

    assert single.last_event_id == FINAL_CURSOR
    assert batch.last_event_id == FINAL_CURSOR

    assert_no_truth(single_events)
    assert_no_truth(batch_events)


def test_yen_uses_styx_exponent(first_record):
    first_record["amount_sent"] = {
        "minor_units": 18000,
        "currency": "JPY",
    }

    event = StyxEventSource.adapt(first_record)

    assert event.amount_paid == 180.0
    assert event.payment_currency == "Yen"


def test_bitcoin_minor_units(first_record):
    first_record["amount_sent"] = {
        "minor_units": 100000000,
        "currency": "BTC",
    }

    event = StyxEventSource.adapt(first_record)

    assert event.amount_paid == 1.0
    assert event.payment_currency == "Bitcoin"


def test_unknown_currency_rejected(first_record):
    first_record["amount_sent"]["currency"] = "UNKNOWN"

    with pytest.raises(ValueError, match="Unsupported"):
        StyxEventSource.adapt(first_record)


def test_truth_fields_rejected(first_record):
    first_record["is_fraud"] = True

    with pytest.raises(ValueError, match="Unexpected"):
        StyxEventSource.adapt(first_record)


def test_control_frame_preserves_cursor():
    source = StyxSseSource(
        "test-simulation",
        last_event_id="test-simulation:2",
    )

    events = list(source.iter_lines([
        "event: heartbeat",
        "data: {}",
        "",
    ]))

    assert events == []
    assert source.last_event_id == "test-simulation:2"


def test_cursor_advances_after_frame(first_record):
    source = StyxSseSource(
        "test-simulation",
        last_event_id="test-simulation:2",
    )

    payload = json.dumps({
        "seq": 3,
        "transactions": [first_record],
    })

    stream = source.iter_lines([
        "event: tx_batch",
        f"data: {payload}",
        "id: test-simulation:3",
        "",
    ])

    next(stream)

    assert source.last_event_id == "test-simulation:2"

    with pytest.raises(StopIteration):
        next(stream)

    assert source.last_event_id == "test-simulation:3"


def test_stream_lagged_raises():
    source = StyxSseSource("test-simulation")

    with pytest.raises(RuntimeError, match="lagged"):
        list(source.iter_lines([
            "event: stream_lagged",
            "data: {}",
            "",
        ]))


def test_research_stream_rejected():
    source = StyxSseSource("test-simulation")

    lines = (
        CAPTURES / "research_single.sse"
    ).read_text(encoding="utf-8-sig").splitlines()

    with pytest.raises(ValueError, match="Research truth"):
        list(source.iter_lines(lines))


def test_http_resume_header_and_endpoint():
    def handler(request):
        assert request.method == "GET"

        assert request.url.path == (
            "/api/v1/simulations/test-simulation"
            "/stream/transactions"
        )

        assert request.url.params["framing"] == "single"

        assert request.headers["Last-Event-ID"] == (
            "test-simulation:2"
        )

        assert request.headers["Accept"] == (
            "text/event-stream"
        )

        content = (
            CAPTURES / "transactions_single.sse"
        ).read_bytes()

        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=content,
        )

    transport = httpx.MockTransport(handler)

    with httpx.Client(transport=transport) as client:
        source = StyxSseSource(
            "test-simulation",
            framing="single",
            last_event_id="test-simulation:2",
            client=client,
        )

        assert len(list(source)) == 1059
