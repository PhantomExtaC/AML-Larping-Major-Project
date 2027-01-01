import pytest
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.core.schemas import GroundTruthRecord
from backend.services.storage.sqlite_storage import SQLiteStorage
from backend.tests.test_storage_queries import (
    make_decision,
    make_event,
)


@pytest.fixture
def storage(tmp_path):
    store = SQLiteStorage(
        tmp_path / "api.sqlite",
        run_id="api-test",
    )

    for transaction_id in (1, 2, 3):
        event = make_event(transaction_id)

        event.sim_metadata = {
            "is_laundering": 1,
            "scenario_id": "research-only",
        }

        store.save_first_result(
            event,
            make_decision(
                transaction_id,
                alert=(transaction_id == 2),
            ),
        )

    store.save_ground_truth(
        GroundTruthRecord(
            transaction_id=2,
            is_laundering=1,
            scenario_id="research-only",
        )
    )

    return store


@pytest.fixture
def client(storage):
    with TestClient(create_app(storage)) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_transactions(client):
    response = client.get("/api/v1/transactions")

    assert response.status_code == 200
    assert len(response.json()["items"]) == 3


def test_pagination(client):
    response = client.get(
        "/api/v1/transactions",
        params={"limit": 1, "offset": 1},
    )

    assert response.status_code == 200

    items = response.json()["items"]

    assert len(items) == 1
    assert items[0]["transaction"]["transaction_id"] == 2


def test_transaction_details(client):
    response = client.get("/api/v1/transactions/2")

    assert response.status_code == 200
    assert response.json()["decision"]["decision"] == "alert"


def test_missing_transaction(client):
    response = client.get("/api/v1/transactions/999")

    assert response.status_code == 404


def test_alerts(client):
    response = client.get("/api/v1/alerts")

    assert response.status_code == 200

    items = response.json()["items"]

    assert len(items) == 1
    assert items[0]["transaction"]["transaction_id"] == 2


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/transactions",
        "/api/v1/transactions/2",
        "/api/v1/alerts",
    ],
)
def test_truth_isolation(client, path):
    response = client.get(path)

    assert response.status_code == 200
    assert "is_laundering" not in response.text
    assert "scenario_id" not in response.text
    assert "sim_metadata" not in response.text


def test_invalid_pagination(client):
    response = client.get(
        "/api/v1/transactions",
        params={"limit": 1001},
    )

    assert response.status_code == 422


def test_missing_investigation(client):
    response = client.get("/api/v1/investigations/2")

    assert response.status_code == 404


def test_failed_investigation(client, storage):
    storage.save_investigation(
        transaction_id=2,
        status="failed",
        error_message="Internal exception details.",
    )

    response = client.get("/api/v1/investigations/2")

    assert response.status_code == 200
    assert response.json()["status"] == "failed"
    assert response.json()["result"] is None
    assert "Internal exception" not in response.text


def test_completed_investigation(client, storage):
    storage.save_investigation(
        transaction_id=2,
        status="completed",
        result={
            "investigation_id": "test-investigation",
            "transaction_id": 2,
            "graph_risk_score": 0.8,
            "graph_availability": "graph_available",
            "investigation_status": "completed",
            "nodes_examined": 5,
            "edges_examined": 4,
            "lookback_window": 30,
            "max_hops": 2,
            "graph_statistics": {
                "fan_in": 2,
                "fan_out": 3,
                "cycles": 0,
                "is_laundering": 1,
            },
            "suspicious_patterns": [],
            "relevant_counterparties": [],
            "model_version": "test-graph",
            "processing_latency": 5.0,
        },
    )

    response = client.get("/api/v1/investigations/2")

    assert response.status_code == 200
    assert response.json()["result"]["graph_risk_score"] == 0.8
    assert "is_laundering" not in response.text


def test_openapi_contract(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/api/v1/transactions" in paths
    assert "/api/v1/transactions/{transaction_id}" in paths
    assert "/api/v1/alerts" in paths
    assert "/api/v1/investigations/{transaction_id}" in paths
