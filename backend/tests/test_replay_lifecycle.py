import time

import pytest
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.api.replay import ReplayPlan
from backend.services.features.online_feature_engine import OnlineFeatureEngine
from backend.services.graph_models.null_scorer import NullScorer
from backend.services.inference.registry import load_tabular_runtime
from backend.services.storage.sqlite_storage import SQLiteStorage
from backend.tests.test_storage_queries import make_event


def build_plan(request):
    events = [
        make_event(transaction_id)
        for transaction_id in range(1, request.max_events + 1)
    ]

    return ReplayPlan(
        runtime=load_tabular_runtime(),
        feature_engine=OnlineFeatureEngine(),
        graph_scorer=NullScorer(),
        events=events,
        warmup_ids={1},
    )


@pytest.fixture
def client(tmp_path):
    storage = SQLiteStorage(
        tmp_path / "lifecycle.sqlite",
        run_id="lifecycle-test",
    )

    with TestClient(
        create_app(
            storage=storage,
            prepare=build_plan,
        )
    ) as test_client:
        yield test_client


def wait_for_completion(client):
    deadline = time.monotonic() + 30

    while time.monotonic() < deadline:
        status = client.get(
            "/api/v1/simulation/status"
        ).json()

        if status["phase"] in (
            "completed",
            "failed",
            "cancelled",
        ):
            return status

        time.sleep(0.05)

    pytest.fail("Replay did not finish within 30 seconds.")


def test_initial_status(client):
    status = client.get(
        "/api/v1/simulation/status"
    ).json()

    assert status["phase"] == "idle"
    assert status["active"] is False
    assert status["processed_count"] == 0

    models = client.get("/api/v1/models").json()

    assert models["loaded"] is False


def test_replay_lifecycle(client):
    response = client.post(
        "/api/v1/simulation/start",
        json={"source": "ibm", "max_events": 4},
    )

    assert response.status_code == 202
    assert response.json()["phase"] == "preparing"

    status = wait_for_completion(client)

    assert status["phase"] == "completed"
    assert status["active"] is False
    assert status["processed_count"] == 3
    assert status["error"] is None

    metrics = client.get("/api/v1/metrics").json()

    assert metrics["received"] == 4
    assert metrics["warmup"] == 1
    assert metrics["scored"] == 3
    assert metrics["persisted_decisions"] == 3

    assert (
        metrics["investigations_completed"]
        + metrics["investigations_failed"]
        == metrics["escalated"] - metrics["deferred"]
    )

    models = client.get("/api/v1/models").json()

    assert models["loaded"] is True
    assert models["tabular"]["n_features"] == 132
    assert models["graph_scorer"] == "NullScorer"

    items = client.get(
        "/api/v1/transactions"
    ).json()["items"]

    assert len(items) == 3

    assert all(
        item["transaction"]["transaction_id"] != 1
        for item in items
    )


def test_duplicate_start_rejected(client):
    request = {"source": "ibm", "max_events": 4}

    assert client.post(
        "/api/v1/simulation/start",
        json=request,
    ).status_code == 202

    response = client.post(
        "/api/v1/simulation/start",
        json=request,
    )

    assert response.status_code == 409

    assert wait_for_completion(client)["phase"] == "completed"


@pytest.mark.parametrize(
    "body",
    [
        {"source": "unknown", "max_events": 10},
        {"source": "ibm", "max_events": 0},
        {"source": "ibm", "max_events": 10001},
    ],
)
def test_invalid_replay_request(client, body):
    response = client.post(
        "/api/v1/simulation/start",
        json=body,
    )

    assert response.status_code == 422


def test_failed_preparation(tmp_path):
    storage = SQLiteStorage(
        tmp_path / "failed.sqlite",
        run_id="failed-test",
    )

    def failing_prepare(_request):
        raise FileNotFoundError(
            "Private filesystem details"
        )

    with TestClient(
        create_app(
            storage=storage,
            prepare=failing_prepare,
        )
    ) as test_client:
        response = test_client.post(
            "/api/v1/simulation/start",
            json={"source": "ibm", "max_events": 4},
        )

        assert response.status_code == 202

        status = wait_for_completion(test_client)

        assert status["phase"] == "failed"
        assert status["active"] is False
        assert status["error"] is not None
        assert "Private filesystem details" not in status["error"]

        assert storage.count_decisions() == 0
