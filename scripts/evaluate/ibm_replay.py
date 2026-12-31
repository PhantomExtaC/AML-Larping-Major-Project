import argparse
import json
import time
import math
import numpy as np
import polars as pl
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from backend.services.features.feature_contract import FeatureContract
from backend.services.features.online_feature_engine import OnlineFeatureEngine, group_by_timestamp
from backend.services.features.snapshot import load_snapshot
from backend.services.inference.registry import load_tabular_runtime
from backend.core.schemas import TransactionEvent

def run_replay(args):
    base_dir = Path(__file__).resolve().parents[2]
    
    if args.split == "test" and not args.allow_test:
        print("WARNING: Test split execution requires --allow-test flag. Thresholds must be frozen before proceeding.")
        exit(1)
        
    split_file = base_dir / f"data/processed/hi_small/modeling/splits/{args.split}.parquet"
    out_dir = Path(args.out) if args.out else base_dir / "results/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading split: {split_file}")
    df = pl.scan_parquet(split_file).sort(["timestamp", "transaction_id"]).collect(engine="streaming")
    
    if args.max_events:
        df = df.head(args.max_events)
        
    labels_dict = dict(zip(df.get_column("transaction_id").to_list(), df.get_column("is_laundering").to_list()))
    
    contract = FeatureContract()
    engine = OnlineFeatureEngine()
    if args.warm_start:
        print(f"Loading snapshot from {args.warm_start}...")
        engine = load_snapshot(Path(args.warm_start))
        
    runtime = load_tabular_runtime(
        config_path=args.model_config,
        contract=contract,
    )

    scorer = runtime.scorer
    policy = runtime.policy
    model_info = scorer.model_info()

    print("Active model:", runtime.model_dir.name)
    print("Threshold source:", runtime.threshold_source)
    print("Alert threshold:", policy.config.alert_threshold)
    print("Escalation threshold:", policy.config.escalation_threshold)

    print("Preparing Event Stream...")
    raw_events = [
        TransactionEvent(event_id=f"evt_{row['transaction_id']}", **row) 
        for row in df.with_columns(pl.col("timestamp").dt.to_string("%Y-%m-%dT%H:%M:%SZ")).to_dicts()
    ]
    batches = group_by_timestamp(raw_events)
    
    results = []
    latencies = []
    feature_memory = {} # Used to debug if drift occurs
    
    print("Starting chronological replay...")
    for batch in tqdm(batches, desc="Replaying"):
        t0 = time.perf_counter()
        features = engine.process_batch(batch)
        f_latency = (time.perf_counter() - t0) * 1000.0
        
        if not features:
            continue
            
        s0 = time.perf_counter()
        scores = scorer.score_rows(features)
        s_latency = (time.perf_counter() - s0) * 1000.0
        
        p0 = time.perf_counter()
        for idx, row in enumerate(features):
            feature_memory[row.transaction_id] = row.features
            decision = policy.process_decision(
                transaction_id=row.transaction_id,
                risk_score=float(scores[idx]),
                model_version=scorer.model_version,
                feature_version=model_info["feature_version"],
                latency_ms=(f_latency + s_latency + (time.perf_counter() - p0) * 1000.0) / len(features)
            )
            results.append(decision)
            latencies.append(decision.latency_ms)

    y_true = np.array([labels_dict[r.transaction_id] for r in results])
    y_scores = np.array([r.risk_score for r in results])
    
    has_positives = y_true.sum() > 0
    pr_auc = average_precision_score(y_true, y_scores) if has_positives else 0.0
    
    alerts = [r for r in results if r.decision == "alert"]
    escalations = [r for r in results if r.escalation_required]
    deferred = [r for r in results if r.investigation_deferred]
    
    if has_positives:
        pred_labels = (y_scores >= policy.config.alert_threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, pred_labels, average='binary', zero_division=0)
    else:
        precision, recall, f1 = 0.0, 0.0, 0.0
    
    k = min(100, len(y_scores))
    top_k_indices = np.argsort(y_scores)[::-1][:k]
    precision_at_100 = y_true[top_k_indices].mean() if k > 0 else 0.0
    
    summary = {
        "split": args.split,
        "active_model": runtime.model_dir.name,
        "model_version": scorer.model_version,
        "feature_version": model_info["feature_version"],
        "threshold_version": policy.threshold_version,
        "threshold_source": runtime.threshold_source,
        "risk_policy": policy.config.model_dump(),
        "events_processed": len(results),
        "mean_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "alerts_generated": len(alerts),
        "escalations_triggered": len(escalations),
        "investigations_deferred": len(deferred),
        "metrics": {
            "pr_auc": float(pr_auc),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "precision_at_100": float(precision_at_100)
        }
    }
    
    with open(out_dir / "replay_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    pl.DataFrame(
        [r.model_dump() for r in results],
        schema_overrides={"escalation_reason": pl.String}
    ).write_parquet(out_dir / "replay_decisions.parquet")
    
    print("\n--- Summary ---")
    print(json.dumps(summary, indent=2))
    
    parity = {"status": "not_checked"}

    if args.split == "validation":
        baseline_dir = base_dir / "research/models/baseline"

        score_columns = {
            (baseline_dir / "xgboost_f4_v1").resolve():
                "xgboost_probability",
            (baseline_dir / "lightgbm_f4_v2").resolve():
                "lightgbm_probability",
        }

        selected_dir = runtime.model_dir.resolve()
        score_column = score_columns.get(selected_dir)
        reference_file = args.offline_predictions

        if (
            reference_file is None
            and selected_dir
            == (baseline_dir / "xgboost_f4_v1").resolve()
        ):
            reference_file = (
                base_dir
                / "results/models/xgboost_f4_v1/validation_predictions.parquet"
            )

        if args.offline_predictions is not None:
            if not reference_file.exists():
                raise FileNotFoundError(reference_file)

            if score_column is None:
                raise ValueError("Unknown model reference score column.")

        if (
            score_column is not None
            and reference_file is not None
            and reference_file.exists()
        ):
            offline = pl.read_parquet(
                reference_file,
                columns=["transaction_id", score_column],
            )

            if offline["transaction_id"].n_unique() != offline.height:
                raise ValueError("Duplicate offline transaction IDs.")

            offline_scores = dict(zip(
                offline["transaction_id"].to_list(),
                offline[score_column].to_list(),
            ))

            matched = 0
            max_diff = 0.0
            worst_tx = None

            for result in results:
                tx_id = result.transaction_id

                if tx_id not in offline_scores:
                    continue

                reference = offline_scores[tx_id]

                if reference is None or not math.isfinite(reference):
                    raise ValueError("Invalid offline probability.")

                if not math.isfinite(result.risk_score):
                    raise ValueError("Invalid replay probability.")

                matched += 1
                diff = abs(result.risk_score - reference)

                if diff > max_diff:
                    max_diff = diff
                    worst_tx = tx_id

            missing = len(results) - matched

            if missing or not matched:
                status = "incomplete"
            elif max_diff > 1e-5:
                status = "drift"
            else:
                status = "pass"

            parity = {
                "status": status,
                "reference_file": str(reference_file),
                "score_column": score_column,
                "matched_rows": matched,
                "missing_rows": missing,
                "max_absolute_difference": max_diff if matched else None,
                "worst_transaction": worst_tx,
                "tolerance": 1e-5,
            }

            if status == "drift" and worst_tx is not None:
                print("WARNING: Replay prediction drift detected.")

                off_row = df.filter(
                    pl.col("transaction_id") == worst_tx
                ).to_dicts()[0]

                on_row = feature_memory[worst_tx]

                for col in contract.numeric_features:
                    online = on_row.get(col)
                    offline_value = off_row.get(col)

                    online_missing = (
                        online is None or math.isnan(online)
                    )

                    offline_missing = (
                        offline_value is None or math.isnan(offline_value)
                    )

                    if online_missing and offline_missing:
                        continue

                    if (
                        online_missing
                        or offline_missing
                        or not math.isclose(
                            online, offline_value,
                            rel_tol=1e-5,
                            abs_tol=1e-5,
                        )
                    ):
                        print(
                            f"[!] {col}: Online={online}, "
                            f"Offline={offline_value}"
                        )
        else:
            parity = {"status": "reference_unavailable"}

    summary["offline_parity"] = parity

    with open(out_dir / "replay_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Offline parity:")
    print(json.dumps(parity, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "test", "tail_stress"])
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--warm-start", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--offline-predictions", type=Path, default=None)
    run_replay(parser.parse_args())