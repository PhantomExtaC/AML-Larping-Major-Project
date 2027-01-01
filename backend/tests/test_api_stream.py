import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.api.main import create_app
from backend.services.storage.sqlite_storage import SQLiteStorage
from backend.tests.test_replay_lifecycle import build_plan


@pytest.fixture
def client(tmp_path):
    storage = SQLiteStorage(
        tmp_path / "stream.sqlite",
        run_id="stream-test",
    )

    with TestClient(
        create_app(
            storage=storage,
            prepare=build_plan,
        )
    ) as test_client:
        yield test_client


def assert_unsubscribed(client):
    deadline = time.monotonic() + 3

    while time.monotonic() < deadline:
        metrics = client.get("/api/v1/metrics").json()

        if metrics["subscribers"] == 0:
            return

        time.sleep(0.05)

    pytest.fail("WebSocket subscription was not removed.")


def test_initial_status(client):
    with client.websocket_connect("/stream") as socket:
        message = socket.receive_json()

        assert message["message_type"] == "simulation_status"
        assert message["status"]["active"] is False

        assert client.get(
            "/api/v1/metrics"
        ).json()["subscribers"] == 1

    assert_unsubscribed(client)


def test_websocket_receives_pipeline_results(client):
    scored_ids = []

    with client.websocket_connect("/stream") as socket:
        initial = socket.receive_json()

        assert initial["status"]["active"] is False

        response = client.post(
            "/api/v1/simulation/start",
            json={"source": "ibm", "max_events": 4},
        )

        assert response.status_code == 202

        completed = False

        for _ in range(64):
            message = socket.receive_json()

            assert "is_laundering" not in message
            assert "truth" not in message

            if message["message_type"] == "transaction_scored":
                scored_ids.append(message["transaction_id"])

            elif message["message_type"] == "simulation_status":
                if not message["status"]["active"]:
                    assert message["status"]["processed_count"] == 3
                    completed = True
                    break

        assert completed
        assert sorted(scored_ids) == [2, 3, 4]

    assert_unsubscribed(client)


def test_websocket_rejects_unapproved_origin(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/stream",
            headers={"origin": "https://unapproved.example"},
        ):
            pass

    assert_unsubscribed(client)
