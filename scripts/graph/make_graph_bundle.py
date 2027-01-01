"""Build results/modules/graph/ from saved runs. Validation only; the test split is never read."""
import hashlib
import json
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, "scripts/graph")
sys.path.insert(0, "scripts/train")
import train_local_v1 as t  # noqa: E402

from backend.services.graph_models.loader import load_graph_model  # noqa: E402
from backend.services.investigation.graph_builder import build_subgraph  # noqa: E402

OUT = Path("results/modules/graph")
for folder in ("tables", "figures"):
    (OUT / folder).mkdir(parents=True, exist_ok=True)

# 1. Model results, read from the saved run files.
models = Path("research/models/graph/graphsage_edge")
v0 = json.loads((models / "v0-baseline-weak/manifest.json").read_text("utf-8"))["reported_metrics"]
v1 = json.loads((models / "v1-local/manifest.json").read_text("utf-8"))
results = pd.DataFrame([
    ["v0-baseline-weak", "all validation rows, full training graph", round(v0["val_pr_auc"], 4)],
    ["v1-local", "reweighted validation sample, local subgraphs", round(v1["reported_metrics"]["val_pr_auc_estimated"], 4)],
], columns=["model", "evaluation", "val_pr_auc"])
results.to_csv(OUT / "tables/results.csv", index=False)

curve = pd.read_csv(OUT / "tables/v1_local_training.csv")
plt.plot(curve["epoch"], curve["val_pr_auc_estimated"], marker="o")
plt.xlabel("Epoch")
plt.ylabel("Estimated validation PR-AUC")
plt.title("v1-local training (synthetic data)")
plt.savefig(OUT / "figures/v1_local_training.png", dpi=150, bbox_inches="tight")

# 2. Cost: build a subgraph and score it, one event at a time, as online.
train, val = t.load("train_edges.parquet"), t.load("validation_edges.parquet")
store = t.fill_store([train, val])
sample = val.sample(min(len(val), 500), random_state=t.SEED)
scorer = load_graph_model(models / "v1-local")
build_ms, score_ms, statuses = [], [], []
for row in sample.to_dict("records"):
    event = SimpleNamespace(**row)
    start = time.perf_counter()
    graph = build_subgraph(store, event.sender_id, event.receiver_id, event.timestamp)
    middle = time.perf_counter()
    result = scorer.score(graph, event, {"edge_features": row})
    build_ms.append((middle - start) * 1000)
    score_ms.append((time.perf_counter() - middle) * 1000)
    statuses.append(result.availability.value)

cost = pd.DataFrame(
    [[step, len(values), round(float(np.percentile(values, 50)), 2), round(float(np.percentile(values, 95)), 2)]
     for step, values in (("build subgraph", build_ms), ("score on CPU", score_ms))],
    columns=["step", "events", "p50_ms", "p95_ms"])
cost.to_csv(OUT / "tables/cost.csv", index=False)
history = pd.Series(statuses).value_counts().rename_axis("availability").reset_index(name="events")
history.to_csv(OUT / "tables/history_availability.csv", index=False)


def table(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False))


h1_file = OUT / "tables/h1_hybrid.csv"
h1 = "" if not h1_file.exists() else (
    "### H1: three graph statistics added to the tabular features (tables/h1_hybrid.csv)\n\n"
    + table(pd.read_csv(h1_file))
    + "\n\nBoth arms use the same sampled rows and settings, with three seeds. The graph arm scored higher for every seed. "
    "Compare only within this table. Validation was also used for early stopping. "
    "Which statistic matters was not tested.")
styx_file = OUT / "styx_section.md"
styx = styx_file.read_text("utf-8") if styx_file.exists() else ""
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
(OUT / "REPORT.md").write_text(f"""# Graph results report

## 1. What this module does
It builds a small account graph from transactions strictly before the one being checked,
scores it with a GraphSAGE model, and lists the patterns found as evidence.
It runs after the tabular decision and never changes that decision. Scores are not blended.

## 2. Setup
Data folder: data/processed/hi_small/graph_v1. Training used the training split; model choice used validation.
Features and seeds are in each bundle manifest. Commit: {commit}.

## 3. Main results (tables/results.csv)
{table(results)}

The two rows were evaluated differently, so they are not an exact like-for-like comparison.
Both are far below the tabular models.

## 4. Ablations and trial and error
- v0 is a local rerun of the Colab notebook, using training-set account totals for every transaction.
- v1-local computes account features from the local subgraph, the same way as online use.
  Its validation score was unstable between epochs (figures/v1_local_training.png, made by scripts/graph/make_graph_bundle.py).
- The newest PyTorch release failed with torch_geometric, so version 2.11 was used.
- No ablation has isolated which change caused the difference between v0 and v1-local.

{h1}

## 5. Explainability results
Each investigation lists loops, fan-in, fan-out, pass-through and the edges involved.
These are deterministic patterns, not measures of what changed the model score. Not yet evaluated with users.

{styx}## 6. Cost and speed (tables/cost.csv)
{table(cost)}

History availability for the same events (tables/history_availability.csv):

{table(history)}

## 7. Limitations
- The data is synthetic. Scores are uncalibrated and are not probabilities.
- Validation chose the best epoch, so its score may be optimistic. The test split was not used.
- The v1-local score is estimated from sampled negatives, with one seed.
- Cycle detection does not check that transfers happened in time order.
- Amounts in different currencies are added without conversion.
- Timing was measured on one PC, outside the live system.

## 8. How to reproduce
- results.csv: python scripts/train/reproduce_graphsage_v0.py and python scripts/graph/train_local_v1.py
- v1_local_training.csv: python scripts/graph/train_local_v1.py
- cost.csv and history_availability.csv: python scripts/graph/make_graph_bundle.py
""", encoding="utf-8")


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "manifest.json")
(OUT / "manifest.json").write_text(json.dumps({
    "commit": commit, "date": str(date.today()), "seeds": [t.SEED],
    "data_checksums": {p.name: sha(p) for p in sorted(t.v0.DATA.glob("*")) if p.is_file() and not p.name.startswith("test")},
    "files": {p.relative_to(OUT).as_posix(): sha(p) for p in files},
}, indent=2) + "\n", encoding="utf-8")
print(table(results), table(cost), table(history), sep="\n\n")

