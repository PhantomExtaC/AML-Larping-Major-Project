import sqlite3
from contextlib import closing

import pytest

from backend.core.schemas import (
    DecisionRecord,
    GroundTruthRecord,
)
from backend.services.pipeline.sources import StyxEventSource
from backend.services.storage.sqlite_storage import SQLiteStorage


@pytest.fixture
def storage(tmp_path):
    return SQLiteStorage(
        tmp_path / "aml.sqlite3",
        run_id="test-run",
    )


@pytest.fixture
def event():
    return StyxEventSource.adapt({
        "transaction_id": "TX-000000000001",
        "timestamp_epoch": 1661990400,
        "source_bank": "BNK-000001",
        "source_account": "ACC-00000001",
        "destination_bank": "BNK-000002",
        "destination_account": "ACC-00000002",
        "amount_sent": {
            "minor_units": 12500,
            "currency": "USD",
        },
        "amount_received": {
            "minor_units": 12500,
            "currency": "USD",
        },
        "payment_format": "Wire",
    })


@pytest.fixture
def decision():
    return DecisionRecord(
        transaction_id=1,
        risk_score=0.99,
        risk_band="critical",
        decision="alert",
        escalation_required=True,
        escalation_reason="HIGH_SCORE",
        investigation_deferred=False,
        model_version="test-model",
        feature_version="f4_v1",
        threshold_version="test-policy",
        scoring_timestamp="2027-01-01T00:00:00Z",
        latency_ms=2.0,
    )


def test_wal_enabled(storage):
    with closing(sqlite3.connect(storage.path)) as connection:
        mode = connection.execute(
            "PRAGMA journal_mode"
        ).fetchone()[0]

    assert mode == "wal"


def test_transaction_decision_round_trip(
    storage, event, decision
):
    storage.save_first_result(event, decision)

    assert storage.get_transaction(1) == event
    assert storage.get_decision(1) == decision
    assert storage.has_decision(1)
    assert storage.count_decisions() == 1
    assert storage.count_alerts() == 1


def test_clear_transaction_creates_no_alert(
    storage, event, decision
):
    clear = decision.model_copy(update={
        "decision": "clear",
        "risk_band": "low",
        "risk_score": 0.001,
        "escalation_required": False,
        "escalation_reason": None,
    })

    storage.save_first_result(event, clear)

    assert storage.count_decisions() == 1
    assert storage.count_alerts() == 0


def test_ground_truth_isolation(
    storage, event, decision
):
    truth = GroundTruthRecord(
        transaction_id=1,
        is_laundering=1,
        scenario_id="research-only",
    )

    storage.save_ground_truth(truth)

    storage.save_first_result(event, decision)

    assert storage.get_ground_truth(1) == truth

    stored_event = storage.get_transaction(1)
    stored_decision = storage.get_decision(1)

    assert "is_laundering" not in stored_event.model_dump()
    assert "scenario_id" not in stored_event.model_dump()
    assert "is_laundering" not in stored_decision.model_dump()
    assert stored_event.sim_metadata is None


def test_mismatched_ids_rejected(
    storage, event, decision
):
    wrong = decision.model_copy(
        update={"transaction_id": 999}
    )

    with pytest.raises(ValueError, match="IDs differ"):
        storage.save_first_result(event, wrong)

    assert storage.get_transaction(1) is None
    assert storage.count_decisions() == 0


def test_duplicate_cannot_overwrite_decision(
    storage, event, decision
):
    storage.save_first_result(event, decision)

    changed = decision.model_copy(
        update={"risk_score": 0.01}
    )

    with pytest.raises(sqlite3.IntegrityError):
        storage.save_first_result(event, changed)

    assert storage.get_decision(1) == decision
    assert storage.count_decisions() == 1


def test_atomic_batch_rollback(
    storage, event, decision
):
    with closing(sqlite3.connect(storage.path)) as connection:
        connection.execute("""
            CREATE TRIGGER injected_failure
            BEFORE INSERT ON decisions
            WHEN NEW.transaction_id = 2
            BEGIN
                SELECT RAISE(ABORT, 'injected failure');
            END;
        """)

        connection.commit()

    second_event = event.model_copy(update={
        "transaction_id": 2,
        "event_id": "evt_2",
    })

    second_decision = decision.model_copy(update={
        "transaction_id": 2,
    })

    with pytest.raises(sqlite3.IntegrityError):
        storage.save_first_results([
            (event, decision),
            (second_event, second_decision),
        ])

    assert storage.get_transaction(1) is None
    assert storage.get_transaction(2) is None
    assert storage.count_decisions() == 0
    assert storage.count_alerts() == 0


def test_run_isolation(storage, event, decision):
    storage.save_first_result(event, decision)

    other_run = SQLiteStorage(
        storage.path,
        run_id="other-run",
    )

    assert other_run.count_decisions() == 0

    other_decision = decision.model_copy(
        update={"risk_score": 0.98}
    )

    other_run.save_first_result(event, other_decision)

    assert storage.get_decision(1) == decision
    assert other_run.get_decision(1) == other_decision

    assert storage.count_decisions() == 1
    assert other_run.count_decisions() == 1


def test_investigation_failure_preserves_decision(
    storage, event, decision
):
    storage.save_first_result(event, decision)

    storage.save_investigation(
        transaction_id=1,
        status="failed",
        error_message="Injected investigation failure",
    )

    assert storage.get_decision(1) == decision

    investigation = storage.get_investigation(1)

    assert investigation["status"] == "failed"
    assert investigation["result"] is None
    assert storage.count_decisions() == 1
