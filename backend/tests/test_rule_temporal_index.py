import pytest

from backend.services.rules.temporal_index import TemporalRuleIndex
from backend.tests.test_storage_queries import make_event


def event(
    transaction_id,
    sender,
    receiver,
    timestamp,
    amount=100.0,
    currency="US Dollar",
):
    return make_event(transaction_id).model_copy(
        update={
            "sender_id": sender,
            "receiver_id": receiver,
            "timestamp": timestamp,
            "amount_received": amount,
            "receiving_currency": currency,
        }
    )


T0 = "2022-09-01T00:00:00Z"
T1 = "2022-09-01T00:00:01Z"
T10 = "2022-09-01T00:00:10Z"
T11 = "2022-09-01T00:00:11Z"
T100 = "2022-09-01T00:01:40Z"


def test_same_timestamp_isolation():
    index = TemporalRuleIndex([60])

    batch = [
        event(1, "A", "B", T0),
        event(2, "C", "B", T0),
    ]

    index.begin_batch(T0)

    assert index.window(60).incoming_unique("B") == 0

    for item in batch:
        index.require_timestamp(item.timestamp)

        assert index.window(60).incoming_unique("B") == 0

    index.commit_batch(batch)

    index.begin_batch(T1)

    assert index.window(60).incoming_unique("B") == 2


def test_unique_counterparties_and_pairs():
    index = TemporalRuleIndex([60])

    index.begin_batch(T0)

    index.commit_batch([
        event(1, "A", "B", T0),
        event(2, "A", "B", T0),
        event(3, "C", "B", T0),
        event(4, "B", "A", T0),
    ])

    index.begin_batch(T1)

    window = index.window(60)

    assert window.incoming_unique("B") == 2
    assert window.outgoing_unique("A") == 1
    assert window.pair_count("A", "B") == 2
    assert window.pair_count("B", "A") == 1
    assert window.edge_count == 4


def test_window_expiration():
    index = TemporalRuleIndex([10, 20])

    index.begin_batch(T0)
    index.commit_batch([
        event(1, "A", "B", T0)
    ])

    index.begin_batch(T10)

    # Exactly on the lower boundary is retained.
    assert index.window(10).pair_count("A", "B") == 1

    index.commit_batch([
        event(2, "B", "C", T10)
    ])

    index.begin_batch(T11)

    assert index.window(10).pair_count("A", "B") == 0
    assert index.window(20).pair_count("A", "B") == 1
    assert index.window(10).incoming_unique("B") == 0
    assert index.window(10).incoming_amount(
        "B", "US Dollar"
    ) == 0.0


def test_currency_separation():
    index = TemporalRuleIndex([60])

    index.begin_batch(T0)

    index.commit_batch([
        event(1, "A", "B", T0, 100.0, "US Dollar"),
        event(2, "C", "B", T0, 30.0, "Euro"),
        event(3, "D", "B", T0, 50.0, "US Dollar"),
    ])

    index.begin_batch(T1)

    window = index.window(60)

    assert window.incoming_amount(
        "B", "US Dollar"
    ) == 150.0

    assert window.incoming_amount(
        "B", "Euro"
    ) == 30.0

    assert window.incoming_amount(
        "B", "Yen"
    ) == 0.0


def test_activity_age_and_self_transfer():
    index = TemporalRuleIndex([60])

    index.begin_batch(T0)

    assert index.activity_age_seconds("A") is None

    index.commit_batch([
        event(1, "A", "A", T0),
    ])

    index.begin_batch(T100)

    assert index.activity_age_seconds("A") == 100.0
    assert index.activity_age_seconds("B") is None

    assert index.window(60).edge_count == 0


def test_mixed_timestamp_rejected_without_partial_update():
    index = TemporalRuleIndex([60])

    index.begin_batch(T0)

    with pytest.raises(
        ValueError,
        match="differs",
    ):
        index.commit_batch([
            event(1, "A", "B", T0),
            event(2, "C", "D", T1),
        ])

    assert index.window(60).edge_count == 0

    index.commit_batch([
        event(1, "A", "B", T0),
    ])

    index.begin_batch(T1)

    assert index.window(60).pair_count("A", "B") == 1
    assert index.window(60).pair_count("C", "D") == 0


@pytest.mark.parametrize("timestamp", [T0, T1])
def test_nonchronological_batch_rejected(timestamp):
    index = TemporalRuleIndex([60])

    index.begin_batch(T1)

    index.commit_batch([
        event(1, "A", "B", T1),
    ])

    with pytest.raises(
        ValueError,
        match="strictly increasing",
    ):
        index.begin_batch(timestamp)


def test_queries_require_active_batch():
    index = TemporalRuleIndex([60])

    with pytest.raises(RuntimeError):
        index.window(60)

    with pytest.raises(RuntimeError):
        index.activity_age_seconds("A")

    with pytest.raises(RuntimeError):
        index.commit_batch([
            event(1, "A", "B", T0),
        ])


@pytest.mark.parametrize("duration", [0, -1, True])
def test_invalid_window_duration(duration):
    with pytest.raises(ValueError):
        TemporalRuleIndex([duration])
