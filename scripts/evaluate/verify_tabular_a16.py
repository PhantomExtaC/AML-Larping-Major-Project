import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb
import yaml

from scripts.train.tabular_common import (
    VALIDATION_FILE,
    build_matrix,
    probability_metrics,
)

ROOT = Path("research/models/baseline")
XGB_DIR = ROOT / "xgboost_f4_v1"
LGB_DIR = ROOT / "lightgbm_f4_v2"

TABLES = Path("results/modules/tabular/tables")
LOCAL = Path("results/reports/local_check/a16")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)

    xgb_definition = (
        XGB_DIR / "feature_definition.json"
    ).read_bytes()

    lgb_definition = (
        LGB_DIR / "feature_definition.json"
    ).read_bytes()

    if xgb_definition != lgb_definition:
        raise ValueError("Feature definitions do not match.")

    definition = json.loads(xgb_definition)
    names = definition["feature_names"]

    print("Building validation matrix...", flush=True)

    X, y, ids = build_matrix(
        VALIDATION_FILE,
        definition,
        keep_transaction_ids=True,
    )

    if ids is None or len(np.unique(ids)) != len(ids):
        raise ValueError("Missing or duplicate transaction IDs.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid validation labels.")

    print("Validation matrix:", X.shape, flush=True)
    print("Positive labels:", int(y.sum()), flush=True)

    print("Scoring XGBoost...", flush=True)

    xgb_model = xgb.Booster()
    xgb_model.load_model(str(XGB_DIR / "model.json"))

    if xgb_model.feature_names != names:
        raise ValueError("XGBoost feature names do not match.")

    xgb_scores = xgb_model.predict(
    xgb.DMatrix(
        X,
        feature_names=names,
        missing=np.nan,
    ),
    iteration_range=(0, xgb_model.best_iteration + 1),
)

    print("Checking XGBoost reference predictions...", flush=True)

    reference = pl.read_parquet(
        "results/models/xgboost_f4_v1/validation_predictions.parquet"
    ).sort("transaction_id")

    order = np.argsort(ids)

    if not np.array_equal(
        reference["transaction_id"].to_numpy(),
        ids[order],
    ):
        raise ValueError("Reference transaction IDs do not match.")

    if not np.array_equal(
        reference["true_label"].to_numpy(),
        y[order],
    ):
        raise ValueError("Reference labels do not match.")

    max_diff = float(
        np.max(
            np.abs(
                xgb_scores[order]
                - reference["xgboost_probability"].to_numpy()
            )
        )
    )

    print("Offline XGBoost maximum difference:", max_diff)

    if max_diff > 1e-5:
        raise ValueError(
            "XGBoost scores differ from the reference. "
            "Check model iteration settings before continuing."
        )

    print("Scoring LightGBM v2...", flush=True)

    lgb_model = lgb.Booster(
        model_file=str(LGB_DIR / "model.txt")
    )

    if lgb_model.feature_name() != names:
        raise ValueError("LightGBM feature names do not match.")

    lgb_scores = lgb_model.predict(X)

    models = {
        "xgboost_f4_v1": xgb_scores,
        "lightgbm_f4_v2": lgb_scores,
    }

    for model_name, scores in models.items():
        if not np.isfinite(scores).all():
            raise ValueError(f"Invalid scores: {model_name}")

    metrics = []

    for model_name, scores in models.items():
        measured = probability_metrics(y, scores)

        manifest = json.loads(
            (ROOT / model_name / "manifest.json").read_text(
                encoding="utf-8"
            )
        )["validation_metrics"]

        metrics.append({
            "model": model_name,
            **measured,
            "reported_pr_auc": manifest["pr_auc"],
            "pr_auc_difference": (
                measured["pr_auc"] - manifest["pr_auc"]
            ),
        })

    pl.DataFrame(metrics).write_csv(
        TABLES / "a16_validation_metrics.csv"
    )

    policy = yaml.safe_load(
        Path("backend/configs/risk_policy.yaml").read_text(
            encoding="utf-8"
        )
    )

    budget_rows = []

    for budget_name in ("alert", "escalation"):
        threshold = policy[f"{budget_name}_threshold"]

        k = int((xgb_scores >= threshold).sum())

        if k == 0:
            raise ValueError(f"Empty {budget_name} budget.")

        for model_name, scores in models.items():

            # Rank using descending score and ascending ID
            # to break tied scores deterministically.
            ranked = np.lexsort((ids, -scores))
            selected = ranked[:k]

            tp = int(y[selected].sum())
            fp = k - tp
            fn = int(y.sum()) - tp

            cutoff = float(scores[ranked[k - 1]])

            budget_rows.append({
                "model": model_name,
                "budget_type": budget_name,
                "alerts": k,
                "alerts_per_10k": k / len(y) * 10000,
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "precision": tp / k,
                "recall": tp / int(y.sum()),
                "f1": 2 * tp / (k + int(y.sum())),
                "score_cutoff": cutoff,
                "count_at_cutoff": int((scores >= cutoff).sum()),
            })

    pl.DataFrame(budget_rows).write_csv(
        TABLES / "a16_equal_budget.csv"
    )

    pl.DataFrame({
        "transaction_id": ids,
        "true_label": y,
        "xgboost_probability": xgb_scores,
        "lightgbm_probability": lgb_scores,
    }).write_parquet(
        LOCAL / "validation_predictions.parquet"
    )

    print("\nValidation metrics:")
    print(pl.DataFrame(metrics))

    print("\nEqual-budget comparison:")
    print(pl.DataFrame(budget_rows))

    print("\nA16 evaluation completed.")


if __name__ == "__main__":
    main()
