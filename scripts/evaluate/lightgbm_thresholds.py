"""Give LightGBM thresholds with the same alert and escalation budgets as XGBoost (validation only)."""
import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import yaml

policy = yaml.safe_load(Path("backend/configs/risk_policy.yaml").read_text(encoding="utf-8"))


def load(model, column):
    df = pl.read_parquet(f"results/models/{model}/validation_predictions.parquet")
    return df[column].to_numpy(), df["true_label"].to_numpy()


xgb_scores, xgb_labels = load("xgboost_f4_v1", "xgboost_probability")
lgb_scores, lgb_labels = load("lightgbm_f4_v2", "lightgbm_probability")
if len(xgb_scores) != len(lgb_scores) or xgb_labels.sum() != lgb_labels.sum():
    raise SystemExit("The two prediction files do not cover the same validation data.")

ranked = np.sort(lgb_scores)[::-1]
report = {}
for name in ("alert", "escalation"):
    budget = int((xgb_scores >= policy[f"{name}_threshold"]).sum())
    threshold = float(ranked[budget - 1])
    entry = {"threshold": threshold, "budget_per_10k": round(budget / len(xgb_scores) * 10000, 3)}
    for model, scores, labels, cut in (
        ("xgboost", xgb_scores, xgb_labels, policy[f"{name}_threshold"]),
        ("lightgbm", lgb_scores, lgb_labels, threshold),
    ):
        flagged = scores >= cut
        caught = int(labels[flagged].sum())
        entry[model] = {
            "flagged": int(flagged.sum()),
            "precision": round(caught / max(int(flagged.sum()), 1), 4),
            "recall": round(caught / int(labels.sum()), 4),
        }
    if entry["lightgbm"]["flagged"] > budget * 1.02:
        entry["warning"] = "tied scores: this threshold does not meet the budget"
    report[name] = entry

manifest_file = Path("research/models/baseline/lightgbm_f4_v2/manifest.json")
manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
manifest["thresholds"] = {
    "alert": report["alert"]["threshold"],
    "escalation": report["escalation"]["threshold"],
    "alert_budget_per_10k": report["alert"]["budget_per_10k"],
    "escalation_budget_per_10k": report["escalation"]["budget_per_10k"],
    "selected_on": "validation",
}
manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

training = Path("scripts/train/train_lightgbm_v2.py").read_text(encoding="utf-8")
config = dict(re.findall(r'"(seed|random_state|learning_rate|num_leaves|scale_pos_weight)":\s*([^,\n]+),', training))
metrics = json.loads(Path("results/models/lightgbm_f4_v2/validation_metrics.json").read_text(encoding="utf-8"))

out = Path(f"docs/experiments/liston/{date.today()}_lightgbm_thresholds.md")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(
    "# LightGBM v2 thresholds (validation only, synthetic data)\n\n"
    "Budgets match XGBoost's current thresholds.\n\n"
    f"Training settings:\n```\n{json.dumps(config, indent=2)}\n```\n"
    f"Validation metrics:\n```\n{json.dumps(metrics, indent=2)}\n```\n"
    f"Thresholds:\n```\n{json.dumps(report, indent=2)}\n```\n",
    encoding="utf-8")
print(json.dumps(report, indent=2))
print("wrote", out)
