"""Package the locally reproduced v0 model. Reads training and validation data only."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch_geometric
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scripts/train")
import reproduce_graphsage_v0 as v0  # noqa: E402

OUT = Path("research/models/graph/graphsage_edge/v0-baseline-weak")

nodes = pd.read_parquet(v0.DATA / "nodes.parquet")
columns = ["src", "dst", *v0.EDGE_FEATURES]
train = pd.read_parquet(v0.DATA / "train_edges.parquet", columns=columns)
val = pd.read_parquet(v0.DATA / "validation_edges.parquet", columns=columns)

node_df = v0.clean(nodes[v0.NODE_FEATURES]).copy()
for c in v0.LOG_NODE_COLUMNS:
    node_df[c] = np.log1p(node_df[c].clip(lower=0))
node_scaler = StandardScaler().fit(node_df)
x_all = node_scaler.transform(node_df).astype(np.float32)
edge_scaler = StandardScaler().fit(v0.clean(train[v0.EDGE_FEATURES]))

saved = torch.load(v0.OUT / "model.pt", map_location="cpu", weights_only=True)
encoder, classifier = v0.Encoder(x_all.shape[1]), v0.Classifier()
encoder.load_state_dict(saved["encoder"])
classifier.load_state_dict(saved["classifier"])
encoder.eval(), classifier.eval()

# Parity fixture: a small graph scored by the PyTorch Geometric model.
targets = val.sample(8, random_state=42)
seeds = np.unique(targets[["src", "dst"]].to_numpy())
near = train[train["dst"].isin(seeds)].groupby("dst").head(10)
ids = np.unique(np.concatenate([seeds, near["src"].to_numpy(), near["dst"].to_numpy()]))
local = {n: i for i, n in enumerate(ids)}
edge_index = torch.tensor([[local[s] for s in near["src"]], [local[d] for d in near["dst"]]])
target_index = torch.tensor([[local[s] for s in targets["src"]], [local[d] for d in targets["dst"]]])
x = torch.from_numpy(x_all[ids])
attr = torch.from_numpy(edge_scaler.transform(v0.clean(targets[v0.EDGE_FEATURES])).astype(np.float32))
with torch.no_grad():
    expected = torch.sigmoid(classifier(encoder(x, edge_index), target_index, attr))

OUT.mkdir(parents=True, exist_ok=True)
state = {f"encoder.{k}": t for k, t in saved["encoder"].items()}
state |= {f"classifier.{k}": t for k, t in saved["classifier"].items()}
torch.save(state, OUT / "weights.pt")
(OUT / "parity_fixture.json").write_text(json.dumps({
    "x": x.tolist(), "edge_index": edge_index.tolist(), "targets": target_index.tolist(),
    "target_attr": attr.tolist(), "expected": expected.tolist()}), encoding="utf-8")

report = sorted(Path("docs/experiments/graph").glob("*_graphsage_v0_repro.md"))[-1].read_text(encoding="utf-8")
result = json.loads(re.search(r"```\n(\{.*?\})\n```", report, re.S).group(1))
manifest = {
    "model_name": "graphsage_edge", "version": "v0-baseline-weak", "architecture": "graphsage_edge_v1",
    "framework_versions": {"torch": torch.__version__, "torch_geometric": torch_geometric.__version__},
    "hidden_dim": 96, "embedding_dim": 64, "classifier_dims": [192, 96],
    "node_feature_names": v0.NODE_FEATURES, "edge_feature_names": v0.EDGE_FEATURES,
    "log_node_features": v0.LOG_NODE_COLUMNS,
    "node_scaling": {"mean": node_scaler.mean_.tolist(), "scale": node_scaler.scale_.tolist()},
    "edge_scaling": {"mean": edge_scaler.mean_.tolist(), "scale": edge_scaler.scale_.tolist()},
    "node_feature_mode": "train_static_aggregates",
    "static_node_feature_table": (v0.DATA / "nodes.parquet").as_posix(),
    "training": {"graph_version": "graph_v1", "split": "train", "seed": v0.SEED, "best_epoch": result["best_epoch"]},
    "reported_metrics": {"val_pr_auc": result["val_pr_auc"], "val_roc_auc": result["val_roc_auc"]},
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print("wrote", OUT)
