import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

sys.path.insert(0, "scripts/train")
from tabular_common import VALIDATION_FILE, build_matrix  # noqa: E402

from backend.services.calibration.isotonic import fit_and_check  # noqa: E402
from backend.services.inference.model_loader import load_xgboost_model  # noqa: E402

model_dir = Path("research/models/baseline/xgboost_f4_v1")
definition = json.loads((model_dir / "feature_definition.json").read_text(encoding="utf-8"))
X, y, _ = build_matrix(VALIDATION_FILE, definition)
times = pl.read_parquet(VALIDATION_FILE, columns=["timestamp"])["timestamp"].to_numpy()
order = np.argsort(times, kind="stable")

booster = load_xgboost_model(model_dir / "model.json").booster
scores = booster.predict(xgb.DMatrix(X, feature_names=definition["feature_names"], missing=np.nan))
model, (raw, cal), bins = fit_and_check(scores[order], y[order])

lines = [
    "# Calibration: xgboost_f4_v1", "",
    "Isotonic fit on the earlier half of validation, measured on the later half. Synthetic data.",
    "Early stopping also used validation, so these results may be optimistic.", "",
    f"Brier score, raw: {raw:.6f}", f"Brier score, calibrated: {cal:.6f}", "",
    "| Calibrated range | Rows | Mean estimate | Observed fraud rate |", "|---|---|---|---|",
    *[f"| {lo} to {hi} | {n} | {p:.4f} | {o:.4f} |" for lo, hi, n, p, o in bins],
]
out = Path(f"docs/experiments/liston/{date.today()}_calibration.md")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
(model_dir / "calibration.json").write_text(
    json.dumps({"x": model.X_thresholds_.tolist(), "y": model.y_thresholds_.tolist()}), encoding="utf-8")
print("\n".join(lines))
