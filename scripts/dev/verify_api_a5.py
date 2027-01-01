import argparse
import json
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from backend.api.main import create_app
from backend.core.schemas import StreamMessage
from backend.services.storage.sqlite_storage import SQLiteStorage

OUTPUT = Path("results/reports/local_check/a5")

FORBIDDEN_KEYS = {
    "is_laundering",
    "is_fraud",
    "ground_truth",
    "truth",
    "scenario_id",
    "scenario_type",
    "scenario_version",
    "generation_source",
    "sim_metadata",
    "difficulty",
}


def assert_truth_free(value):
    if isinstance(value, dict):
        assert not FORBIDDEN_KEYS.intersection(value)

        for item in value.values():
            assert_truth_free(item)

    elif isinstance(value, list):
        for item in value:
            assert_truth_free(item)


def get_json(client, path, params=None):
    response = client.get(path, params=params)

    assert response.status_code == 200, (
        path,
        response.status_code,
        response.text,
    )

    payload = response.json()

    assert_truth_free(payload)

    return payload


def collect_pages(client, path):
    items = []
    offset = 0

    while True:
        page = get_json(
            client,
            path,
            params={
                "limit": 1000,
                "offset": offset,
            },
        )

        batch = page["items"]
        items.extend(batch)

        if len(batch) < 1000:
            break

        offset += len(batch)

    return items


def verify(source, max_events, directory):
    print(f"\n=== {source.upper()} A5 API REPLAY ===")

    database = directory / f"{source}.sqlite3"

    storage = SQLiteStorage(
        database,
        run_id=source,
    )

    adapter = TypeAdapter(StreamMessage)

    messages = []
    scored_notifications = {}

    started = time.perf_counter()

    with TestClient(create_app(storage=storage)) as client:
        assert get_json(
            client,
            "/health",
        )["status"] == "ok"

        assert get_json(
            client,
            "/api/v1/simulation/status",
        )["phase"] == "idle"

        with client.websocket_connect("/stream") as stream:
            initial = stream.receive_json()

            assert initial["message_type"] == "simulation_status"
            assert initial["status"]["active"] is False

            assert_truth_free(initial)

            response = client.post(
                "/api/v1/simulation/start",
                json={
                    "source": source,
                    "max_events": max_events,
                },
            )

            assert response.status_code == 202
            assert_truth_free(response.json())

            print("Replay accepted.")

            while True:
                message = stream.receive_json()

                validated = adapter.validate_python(message)

                assert validated.model_dump(
                    mode="json"
                ) == message

                assert_truth_free(message)

                messages.append(message)

                kind = message["message_type"]

                if kind == "transaction_scored":
                    transaction_id = message[
                        "transaction_id"
                    ]

                    assert transaction_id not in scored_notifications

                    scored_notifications[transaction_id] = (
                        message["risk_score"]
                    )

                elif kind == "simulation_status":
                    if not message["status"]["active"]:
                        break

        status = get_json(
            client,
            "/api/v1/simulation/status",
        )

        assert status["phase"] == "completed", status
        assert status["active"] is False

        deadline = time.monotonic() + 5

        while True:
            metrics = get_json(
                client,
                "/api/v1/metrics",
            )

            if metrics["subscribers"] == 0:
                break

            assert time.monotonic() < deadline
            time.sleep(0.05)

        models = get_json(
            client,
            "/api/v1/models",
        )

        transactions = collect_pages(
            client,
            "/api/v1/transactions",
        )

        alerts = collect_pages(
            client,
            "/api/v1/alerts",
        )

        decisions = {
            item["transaction"]["transaction_id"]:
            item["decision"]
            for item in transactions
        }

        assert metrics["received"] == max_events

        assert (
            metrics["scored"] + metrics["warmup"]
            == metrics["received"]
        )

        assert (
            len(decisions)
            == len(transactions)
            == metrics["scored"]
            == metrics["persisted_decisions"]
        )

        assert (
            len(alerts)
            == metrics["alerts"]
            == metrics["persisted_alerts"]
        )

        assert status["processed_count"] == metrics["scored"]

        assert scored_notifications

        for transaction_id, score in scored_notifications.items():
            assert transaction_id in decisions

            assert (
                score
                == decisions[transaction_id]["risk_score"]
            )

        assert (
            metrics["investigations_completed"]
            + metrics["investigations_failed"]
            == metrics["escalated"] - metrics["deferred"]
        )

        for item in transactions:
            decision = item["decision"]

            if (
                decision["escalation_required"]
                and not decision["investigation_deferred"]
            ):
                investigation = get_json(
                    client,
                    f"/api/v1/investigations/{decision['transaction_id']}",
                )

                assert investigation["transaction_id"] == (
                    decision["transaction_id"]
                )

                assert investigation["status"] in (
                    "completed",
                    "failed",
                )

        counts = Counter(
            message["message_type"]
            for message in messages
        )

        assert (
            len(messages)
            + metrics["dropped_notifications"]
            == metrics["published_messages"]
        )

        assert models["loaded"]
        assert models["tabular"]["n_features"] == 132
        assert models["graph_scorer"] == "NullScorer"

    with closing(
        sqlite3.connect(database)
    ) as connection:
        truth_records = connection.execute(
            "SELECT COUNT(*) FROM ground_truth"
        ).fetchone()[0]

        persisted = connection.execute(
            "SELECT COUNT(*) FROM decisions"
        ).fetchone()[0]

    assert truth_records == 0
    assert persisted == metrics["scored"]

    result = {
        "source": source,
        "status": status["phase"],
        "model": models,
        **metrics,
        "rest_transactions": len(transactions),
        "rest_alerts": len(alerts),
        "websocket_received": len(messages),
        "websocket_scored": len(scored_notifications),
        "websocket_message_counts": dict(counts),
        "truth_records": truth_records,
        "elapsed_seconds": time.perf_counter() - started,
    }

    (directory / f"{source}_summary.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )

    with (
        directory / f"{source}_stream.jsonl"
    ).open("w", encoding="utf-8") as output:
        for message in messages:
            output.write(
                json.dumps(message) + "\n"
            )

    print(json.dumps(result, indent=2))
    print(f"PASS: {source} A5 end-to-end replay.")

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        choices=["ibm", "styx", "both"],
        default="both",
    )

    parser.add_argument(
        "--max-events",
        type=int,
        default=2000,
    )

    args = parser.parse_args()

    if not 1 <= args.max_events <= 10000:
        parser.error(
            "--max-events must be between 1 and 10000"
        )

    directory = OUTPUT / f"run_{uuid4().hex[:12]}"

    directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    sources = (
        ["ibm", "styx"]
        if args.source == "both"
        else [args.source]
    )

    results = [
        verify(
            source,
            args.max_events,
            directory,
        )
        for source in sources
    ]

    (directory / "summary.json").write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nA5 end-to-end verification completed.")
    print("Results:", directory)


if __name__ == "__main__":
    main()
