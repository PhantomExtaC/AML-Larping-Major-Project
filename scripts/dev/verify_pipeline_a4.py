import argparse
import asyncio
import json
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import polars as pl

from backend.services.features.online_feature_engine import OnlineFeatureEngine
from backend.services.features.snapshot import load_snapshot
from backend.services.graph_models.null_scorer import NullScorer
from backend.services.inference.registry import load_tabular_runtime
from backend.services.pipeline.event_bus import EventBus
from backend.services.pipeline.orchestrator import PipelineOrchestrator
from backend.services.pipeline.sources import (
    FileReplaySource,
    IbmReplaySource,
)
from backend.services.storage.sqlite_storage import SQLiteStorage


IBM = Path(
    "data/processed/hi_small/modeling/splits"
)

STYX = Path(
    "fixtures/styx/styx_sample_v0"
)

OUTPUT = Path(
    "results/reports/local_check/a4"
)


def numeric_id(value):
    if isinstance(value, str) and value.startswith("TX-"):
        return int(value[3:])

    return int(value)


def load_warmup_ids():
    # Read only generator metadata, not ground-truth labels.
    frame = pl.read_parquet(
        STYX / "truth.parquet",
        columns=[
            "transaction_id",
            "generation_source",
        ],
    )

    warmup = frame.filter(
        pl.col("generation_source").is_in(["WarmUp", "warm_up"])
    )

    return {
        numeric_id(value)
        for value in warmup["transaction_id"].to_list()
    }


async def verify(name, max_events, directory):
    print(f"\n=== {name.upper()} PIPELINE REPLAY ===")

    runtime = load_tabular_runtime()

    print("Model:", runtime.scorer.model_info())
    print("Threshold source:", runtime.threshold_source)

    if name == "ibm":
        engine = load_snapshot(
            IBM / "train_snapshot.pkl"
        )

        source = IbmReplaySource(
            IBM / "validation.parquet",
            max_events=max_events,
        )

        warmup_ids = set()

    else:
        engine = OnlineFeatureEngine()

        source = FileReplaySource(
            STYX / "transactions.parquet",
            max_events=max_events,
        )

        warmup_ids = load_warmup_ids()

    events = list(source)

    expected_warmup = sum(
        event.transaction_id in warmup_ids
        for event in events
    )

    expected_scored = len(events) - expected_warmup

    database = directory / f"{name}.sqlite3"

    storage = SQLiteStorage(
        database,
        run_id=name,
    )

    bus = EventBus(max_pending=256)

    # Deliberately slow subscriber to verify backpressure.
    subscriber = bus.subscribe()

    pipeline = PipelineOrchestrator(
        runtime=runtime,
        storage=storage,
        event_bus=bus,
        graph_scorer=NullScorer(),
        feature_engine=engine,
    )

    started = time.perf_counter()

    stats = await pipeline.run(
        events,
        warmup_ids=warmup_ids,
    )

    elapsed = time.perf_counter() - started

    assert stats.received == len(events)
    assert stats.warmup == expected_warmup
    assert stats.scored == expected_scored

    assert storage.count_decisions() == expected_scored
    assert storage.count_alerts() == stats.alerts

    assert (
        stats.investigations_completed
        + stats.investigations_failed
        == stats.escalated - stats.deferred
    )

    assert (
        bus.published_messages
        == subscriber.pending
        + subscriber.dropped_messages
    )

    with closing(sqlite3.connect(database)) as connection:
        truth_count = connection.execute(
            "SELECT COUNT(*) FROM ground_truth"
        ).fetchone()[0]

        assert truth_count == 0

        decision_count = connection.execute(
            "SELECT COUNT(*) FROM decisions"
        ).fetchone()[0]

        assert decision_count == expected_scored

    result = {
        "source": name,
        "model": runtime.scorer.model_info(),
        "threshold_source": runtime.threshold_source,
        "graph_scorer": "NullScorer",
        **asdict(stats),
        "persisted_decisions": decision_count,
        "truth_records": truth_count,
        "published_messages": bus.published_messages,
        "pending_messages": subscriber.pending,
        "dropped_notifications": subscriber.dropped_messages,
        "elapsed_seconds": elapsed,
    }

    (directory / f"{name}_summary.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(result, indent=2))

    print(f"PASS: {name} pipeline replay.")

    return result


async def main(args):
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

    for name in sources:
        await verify(
            name,
            args.max_events,
            directory,
        )

    print("\nA4 real replay verification completed.")
    print("Results:", directory)


if __name__ == "__main__":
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

    if args.max_events <= 0:
        parser.error("--max-events must be positive")

    asyncio.run(main(args))
