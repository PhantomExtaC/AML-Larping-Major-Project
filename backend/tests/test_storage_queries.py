import pytest

from backend.core.schemas import (
    DecisionRecord,
    GroundTruthRecord,
    TransactionEvent,
)
from backend.services.storage.sqlite_storage import SQLiteStorage


def make_event(transaction_id):
    return TransactionEvent(
        event_id=f"evt_{transaction_id}",
        transaction_id=transaction_id,
        timestamp="2022-09-01T10:00:00Z",
        from_bank="BankA",
        from_account="Account1",
        sender_id="BankA::Account1",
        to_bank="BankB",
        to_account="Account2",
        receiver_id="BankB::Account2",
        amount_paid=100.0,
        amount_paid_log=4.6151205,
        payment_currency="US Dollar",
        amount_received=100.0,
        amount_received_log=4.6151205,
        receiving_currency="US Dollar",
        same_currency_amount_delta=0.0,
        payment_format="Wire",
        is_cross_bank=1,
        is_currency_conversion=0,
        is_self_transfer=0,
        hour=10,
        day_of_week=3,
        day_of_month=1,
    )


def make_decision(transaction_id, alert=False):
    return DecisionRecord(
        transaction_id=transaction_id,
        risk_score=0.99 if alert else 0.01,
        risk_band="critical" if alert else "low",
        decision="alert" if alert else "clear",
        escalation_required=alert,
        model_version="test_model",
        feature_version="f4_v1",
        threshold_version="test_thresholds",
        scoring_timestamp="2022-09-01T10:00:01Z",
        latency_ms=1.0,
    )


@pytest.fixture
def storage(tmp_path):
    store = SQLiteStorage(
        tmp_path / "a5.sqlite",
        run_id="run-a",
    )

    for transaction_id in (1, 2, 3):
        store.save_first_result(
            make_event(transaction_id),
            make_decision(
                transaction_id,
                alert=(transaction_id == 2),
            ),
        )

    return store


def test_transaction_pagination(storage):
    first = storage.list_scored_transactions(limit=2)
    second = storage.list_scored_transactions(
        limit=2,
        offset=2,
    )

    assert [event.transaction_id for event, _ in first] == [3, 2]
    assert [event.transaction_id for event, _ in second] == [1]

    assert storage.list_scored_transactions(
        offset=100
    ) == []


def test_alert_filter(storage):
    results = storage.list_scored_transactions(
        alerts_only=True
    )

    assert len(results) == 1

    event, decision = results[0]

    assert event.transaction_id == 2
    assert decision.decision == "alert"


def test_combined_transaction_lookup(storage):
    result = storage.get_scored_transaction(2)

    assert result is not None

    event, decision = result

    assert event.transaction_id == 2
    assert decision.transaction_id == 2
    assert decision.risk_score == 0.99

    assert storage.get_scored_transaction(999) is None


def test_query_run_isolation(storage, tmp_path):
    other = SQLiteStorage(
        tmp_path / "a5.sqlite",
        run_id="run-b",
    )

    other.save_first_result(
        make_event(1),
        make_decision(1, alert=True),
    )

    assert len(storage.list_scored_transactions()) == 3
    assert len(other.list_scored_transactions()) == 1

    result = storage.get_scored_transaction(1)

    assert result is not None
    assert result[1].decision == "clear"

    result = other.get_scored_transaction(1)

    assert result is not None
    assert result[1].decision == "alert"


def test_ground_truth_not_returned(storage):
    storage.save_ground_truth(
        GroundTruthRecord(
            transaction_id=2,
            is_laundering=1,
        )
    )

    for event, decision in storage.list_scored_transactions():
        assert "is_laundering" not in event.model_dump()
        assert "is_laundering" not in decision.model_dump()

    assert storage.get_ground_truth(2) is not None


@pytest.mark.parametrize(
    ("limit", "offset"),
    [(0, 0), (1001, 0), (10, -1)],
)
def test_invalid_pagination(storage, limit, offset):
    with pytest.raises(ValueError):
        storage.list_scored_transactions(
            limit=limit,
            offset=offset,
        )
