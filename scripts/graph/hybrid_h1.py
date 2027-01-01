"""Same rows and settings, with and without graph features. The test split is never read."""
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

sys.path.insert(0, "scripts/graph")
sys.path.insert(0, "scripts/train")
import train_local_v1 as t  # noqa: E402
from tabular_common import TRAIN_FILE, VALIDATION_FILE, build_matrix  # noqa: E402

from backend.services.investigation.graph_features import (  # noqa: E402
    GRAPH_FEATURE_VERSION, GRAPH_FEATURES, graph_features,
)

NEGATIVES_PER_POSITIVE, VAL_NEGATIVES, SEEDS = 50, 100_000, (42, 43, 44)
definition = json.loads(Path("research/models/baseline/xgboost_f4_v1/feature_definition.json").read_text("utf-8"))


def sample(path, negatives, store):
    """Return matrix, graph features, labels and the weight that restores the true class balance."""
    X, y, ids = build_matrix(path, definition, keep_transaction_ids=True)
    ids = np.asarray(ids)
    rng = np.random.default_rng(42)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    kept = rng.choice(neg, size=min(len(neg), negatives or len(pos) * NEGATIVES_PER_POSITIVE), replace=False)
    rows = np.sort(np.concatenate([pos, kept]))
    info = pd.read_parquet(path, columns=["transaction_id", "sender_id", "receiver_id", "timestamp"])
    info = info.set_index("transaction_id").loc[ids[rows]]
    if not isinstance(info["timestamp"].iloc[0], str):
        info["timestamp"] = info["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    extra = []
    for n, r in enumerate(info.itertuples(index=False)):
        extra.append(graph_features(store, r.sender_id, r.receiver_id, r.timestamp))
        if n % 20000 == 0:
            print(f"  graph features {n}/{len(info)}", flush=True)
    weights = np.where(y[rows] == 1, 1.0, len(neg) / len(kept))
    return X[rows], np.array(extra, dtype=np.float32), y[rows], weights


print("loading edges")
store = t.fill_store([t.load("train_edges.parquet"), t.load("validation_edges.parquet")])
train_X, train_g, train_y, _ = sample(TRAIN_FILE, None, store)
val_X, val_g, val_y, val_w = sample(VALIDATION_FILE, VAL_NEGATIVES, store)

results = []
for name, a, b in (("132 features", train_X, val_X),
                   ("132 + 3 graph", np.hstack([train_X, train_g]), np.hstack([val_X, val_g]))):
    for seed in SEEDS:
        model = xgb.XGBClassifier(
            n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
            eval_metric="aucpr", early_stopping_rounds=40, tree_method="hist", random_state=seed)
        model.fit(a, train_y, eval_set=[(b, val_y)], sample_weight_eval_set=[val_w], verbose=False)
        pr = average_precision_score(val_y, model.predict_proba(b)[:, 1], sample_weight=val_w)
        results.append((name, seed, round(float(pr), 4)))
        print(*results[-1], flush=True)

out = Path("results/modules/graph")
table = pd.DataFrame(results, columns=["features", "seed", "val_pr_auc_estimated"])
table.to_csv(out / "tables/h1_hybrid.csv", index=False)
means = table.groupby("features")["val_pr_auc_estimated"].mean()
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
(out / f"runs/{date.today()}_h1_hybrid.md").write_text(
    f"# H1 hybrid run\n\n- commit: {commit}\n- seeds: {SEEDS}\n- command: python scripts/graph/hybrid_h1.py\n"
    f"- feature version: {GRAPH_FEATURE_VERSION}, added: {', '.join(GRAPH_FEATURES)}\n"
    f"- training rows: {len(train_y)}, validation rows: {len(val_y)} (sampled negatives, reweighted)\n"
    f"- numbers: tables/h1_hybrid.csv\n\n"
    "Both arms use a reduced training sample, so compare them only with each other, not with the full models. "
    "Validation was also used for early stopping. Synthetic data.\n", encoding="utf-8")
print(means.round(4).to_string())
