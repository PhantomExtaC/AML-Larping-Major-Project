import argparse
import hashlib
import json
import time
from itertools import groupby
from pathlib import Path
from uuid import uuid4

import numpy as np
import polars as pl

from backend.core.schemas import FeatureRow
from backend.services.features.snapshot import load_snapshot
from backend.services.pipeline.sources import IbmReplaySource
from backend.services.rules.config import load_rules_config
from backend.services.rules.engine import RuleEngine

SPLITS = Path(
    "data/processed/hi_small/modeling/splits"
)

VALIDATION = SPLITS / "validation.parquet"

OUTPUT = Path(
    "results/reports/local_check/a6"
)

GRAPH_IDS = [
    "G01_FAN_IN",
    "G02_FAN_OUT",
    "G03_RAPID_PASS_THROUGH",
    "G04_DORMANT_REACTIVATION",
    "G05_REPEATED_RECIPROCAL",
]


def offline_batches(
    source,
    feature_names,
    max_events,
):
    query = (
        pl.scan_parquet(VALIDATION)
        .select([
            "transaction_id",
            "timestamp",
            *feature_names,
        ])
        .sort([
            "timestamp",
            "transaction_id",
        ])
    )

    if max_events is not None:
        query = query.head(max_events)

    frame = query.collect(
        engine="streaming"
    )

    pairs = zip(
        source,
        frame.iter_rows(named=True),
        strict=True,
    )

    for _, group in groupby(
        pairs,
        key=lambda pair: pair[0].timestamp,
    ):
        events = []
        features = []

        for transaction, row in group:
            transaction_id = int(
                row["transaction_id"]
            )

            if (
                transaction.transaction_id
                != transaction_id
            ):
                raise ValueError(
                    "Offline feature alignment failed."
                )

            events.append(transaction)

            features.append(
                FeatureRow(
                    transaction_id=transaction_id,
                    features={
                        name: row[name]
                        for name in feature_names
                    },
                )
            )

        yield events, features


def online_batches(source):
    print("Loading training snapshot...")

    engine = load_snapshot(
        SPLITS / "train_snapshot.pkl"
    )

    for _, group in groupby(
        source,
        key=lambda transaction: transaction.timestamp,
    ):
        events = list(group)

        features = engine.process_batch(
            events
        )

        yield events, features


def divide(numerator, denominator):
    if denominator == 0:
        return None

    return numerator / denominator


def evaluate_mask(
    name,
    family,
    mask,
    labels,
    selected_bits,
):
    predicted = (
        (mask & selected_bits) != 0
    )

    positive = labels == 1
    negative = labels == 0

    tp = int(np.count_nonzero(
        predicted & positive
    ))

    fp = int(np.count_nonzero(
        predicted & negative
    ))

    fn = int(np.count_nonzero(
        ~predicted & positive
    ))

    tn = int(np.count_nonzero(
        ~predicted & negative
    ))

    alerts = tp + fp
    rows = len(labels)

    return {
        "rule": name,
        "family": family,
        "rows": rows,
        "positives": tp + fn,
        "alerts": alerts,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": divide(tp, alerts),
        "recall": divide(tp, tp + fn),
        "f1": divide(
            2 * tp,
            2 * tp + fp + fn,
        ),
        "alerts_per_10k": divide(
            alerts * 10000,
            rows,
        ),
    }


def main(args):
    started = time.perf_counter()

    config_path = Path(args.config)

    config = load_rules_config(
        config_path
    )

    engine = RuleEngine(config)

    feature_ids = sorted(
        config.feature_rules
    )

    rule_ids = [
        *feature_ids,
        *GRAPH_IDS,
    ]

    bits = {
        rule_id: 1 << position
        for position, rule_id
        in enumerate(rule_ids)
    }

    feature_names = sorted({
        condition.feature
        for rule in config.feature_rules.values()
        for condition in rule.conditions
    })

    directory = (
        OUTPUT
        / f"run_{uuid4().hex[:12]}"
    )

    directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    config_bytes = config_path.read_bytes()

    (directory / "rules.yaml").write_bytes(
        config_bytes
    )

    print("Feature source:", args.feature_source)
    print("Rule configuration:", config.version)
    print("Graph index: cold start")
    print("Features:", feature_names)
    print("Output:", directory)

    source = IbmReplaySource(
        VALIDATION,
        max_events=args.max_events,
    )

    if args.feature_source == "online":
        batches = online_batches(source)
    else:
        batches = offline_batches(
            source,
            feature_names,
            args.max_events,
        )

    transaction_ids = []
    masks = []

    next_progress = 10000

    # No ground-truth labels are loaded here.
    for events, features in batches:
        results = engine.process_batch(
            events,
            features,
        )

        for transaction in events:
            transaction_id = (
                transaction.transaction_id
            )

            mask = 0

            for hit in results[transaction_id]:
                mask |= bits[hit.rule_id]

            transaction_ids.append(
                transaction_id
            )

            masks.append(mask)

        if len(transaction_ids) >= next_progress:
            print(
                "Transactions evaluated:",
                len(transaction_ids),
            )

            next_progress += 10000

    predictions = pl.DataFrame({
        "transaction_id": transaction_ids,
        "rule_mask": masks,
    })

    predictions.write_parquet(
        directory / "rule_predictions.parquet"
    )

    print(
        "Label-free predictions saved:",
        predictions.height,
    )

    # Load ground truth only after making and saving predictions.
    labels = (
        pl.scan_parquet(VALIDATION)
        .select([
            "transaction_id",
            "is_laundering",
        ])
        .collect(
            engine="streaming"
        )
    )

    joined = predictions.join(
        labels,
        on="transaction_id",
        how="left",
        validate="1:1",
    )

    assert joined.height == predictions.height

    assert (
        joined["is_laundering"]
        .null_count() == 0
    )

    truth = joined[
        "is_laundering"
    ].to_numpy()

    mask = joined[
        "rule_mask"
    ].to_numpy()

    assert np.isin(
        truth,
        [0, 1],
    ).all()

    metrics = []

    for rule_id in rule_ids:
        family = (
            "feature"
            if rule_id in feature_ids
            else "graph"
        )

        metrics.append(
            evaluate_mask(
                rule_id,
                family,
                mask,
                truth,
                bits[rule_id],
            )
        )

    feature_mask = sum(
        bits[rule_id]
        for rule_id in feature_ids
    )

    graph_mask = sum(
        bits[rule_id]
        for rule_id in GRAPH_IDS
    )

    metrics.extend([
        evaluate_mask(
            "FEATURE_ANY",
            "feature",
            mask,
            truth,
            feature_mask,
        ),
        evaluate_mask(
            "GRAPH_ANY",
            "graph",
            mask,
            truth,
            graph_mask,
        ),
        evaluate_mask(
            "ALL_RULES_ANY",
            "combined",
            mask,
            truth,
            feature_mask | graph_mask,
        ),
    ])

    result = pl.DataFrame(metrics)

    result.write_csv(
        directory / "a6_rule_metrics.csv"
    )

    summary = {
        "split": "validation",
        "feature_source": args.feature_source,
        "graph_initial_state": "cold_start",
        "rows": len(truth),
        "positives": int(truth.sum()),
        "rule_version": config.version,
        "config_sha256": hashlib.sha256(
            config_bytes
        ).hexdigest(),
        "graph_escalation_enabled": (
            config.graph_escalation_enabled
        ),
        "rule_bits": bits,
        "labels_joined_after_prediction": True,
        "elapsed_seconds": (
            time.perf_counter() - started
        ),
        "metrics": metrics,
    }

    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nRule-family results:")

    print(
        result.select([
            "rule",
            "alerts",
            "precision",
            "recall",
            "f1",
            "alerts_per_10k",
        ])
    )

    print("\nRows:", len(truth))
    print("Positives:", int(truth.sum()))

    print(
        "Elapsed seconds:",
        summary["elapsed_seconds"],
    )

    print("Results:", directory)
    print("A6 validation benchmark completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--feature-source",
        choices=["offline", "online"],
        default="offline",
    )

    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--config",
        default="backend/configs/rules.yaml",
    )

    args = parser.parse_args()

    if (
        args.max_events is not None
        and args.max_events <= 0
    ):
        parser.error(
            "--max-events must be positive."
        )

    main(args)
