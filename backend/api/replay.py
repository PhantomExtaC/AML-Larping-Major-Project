from dataclasses import dataclass
from pathlib import Path

import polars as pl

from backend.api.response_models import ReplayRequest
from backend.core.schemas import TransactionEvent
from backend.services.features.online_feature_engine import OnlineFeatureEngine
from backend.services.features.snapshot import load_snapshot
from backend.services.graph_models.base import GraphScorer
from backend.services.graph_models.null_scorer import NullScorer
from backend.services.inference.registry import (
    TabularRuntime,
    load_tabular_runtime,
)
from backend.services.pipeline.sources import (
    FileReplaySource,
    IbmReplaySource,
)

ROOT = Path(__file__).resolve().parents[2]
IBM = ROOT / "data/processed/hi_small/modeling/splits"
STYX = ROOT / "fixtures/styx/styx_sample_v0"


@dataclass
class ReplayPlan:
    runtime: TabularRuntime
    feature_engine: OnlineFeatureEngine
    graph_scorer: GraphScorer
    events: list[TransactionEvent]
    warmup_ids: set[int]


def load_warmup_ids() -> set[int]:
    frame = pl.read_parquet(
        STYX / "truth.parquet",
        columns=[
            "transaction_id",
            "generation_source",
        ],
    )

    warmup = frame.filter(
        pl.col("generation_source").is_in(
            ["WarmUp", "warm_up"]
        )
    )

    return {
        int(str(value).removeprefix("TX-"))
        for value in warmup["transaction_id"].to_list()
    }


def prepare_replay(request: ReplayRequest) -> ReplayPlan:
    runtime = load_tabular_runtime()

    if request.source == "ibm":
        engine = load_snapshot(
            IBM / "train_snapshot.pkl"
        )

        source = IbmReplaySource(
            IBM / "validation.parquet",
            max_events=request.max_events,
        )

        events = list(source)
        warmup_ids = set()

    else:
        engine = OnlineFeatureEngine()

        source = FileReplaySource(
            STYX / "transactions.parquet",
            max_events=request.max_events,
        )

        events = list(source)
        warmup_ids = load_warmup_ids()

    return ReplayPlan(
        runtime=runtime,
        feature_engine=engine,
        graph_scorer=NullScorer(),
        events=events,
        warmup_ids=warmup_ids,
    )
