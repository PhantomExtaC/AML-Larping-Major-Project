"""T0: rerun the Colab GraphSAGE model (notebook section "V1 GraphSAGE") locally.

Uses the training and validation splits only. The test split is never read.
"""
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import SAGEConv

DATA = Path("data/processed/hi_small/graph_v1")
OUT = Path("research/models/graph/graphsage_v0_repro")
SEED, NEGATIVE_RATIO, MAX_EPOCHS, PATIENCE = 42, 50, 80, 5

NODE_FEATURES = [
    "train_out_tx_count", "train_out_amount_sum", "train_out_amount_mean", "train_unique_receivers",
    "train_in_tx_count", "train_in_amount_sum", "train_in_amount_mean", "train_unique_senders",
    "train_total_tx_count", "train_total_counterparties", "train_net_flow", "train_flow_balance",
]
LOG_NODE_COLUMNS = NODE_FEATURES[:10]
EDGE_FEATURES = [
    "amount_paid_log", "amount_received_log", "is_cross_bank", "is_currency_conversion",
    "is_self_transfer", "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
    *[f"{r}_tx_count_{w}" for r in ("sender", "receiver") for w in ("10m", "1h", "6h", "24h")],
    "sender_unique_receivers_1h", "sender_unique_receivers_24h",
    "receiver_unique_senders_1h", "receiver_unique_senders_24h",
    "sender_receiver_prior_tx_count", "is_new_counterparty",
    "sender_amount_ratio_to_mean_24h", "sender_amount_zscore_24h",
    "receiver_amount_ratio_to_mean_24h", "receiver_amount_zscore_24h",
    *[f"{r}_{m}_{w}" for r in ("sender", "receiver")
      for m in ("flow_balance", "pass_through_ratio") for w in ("1h", "24h")],
]


class Encoder(nn.Module):
    def __init__(self, node_dim, hidden=96, out=64, dropout=0.25):
        super().__init__()
        self.conv1, self.norm1 = SAGEConv(node_dim, hidden), nn.LayerNorm(hidden)
        self.conv2, self.norm2 = SAGEConv(hidden, out), nn.LayerNorm(out)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.relu(self.norm1(self.conv1(x, edge_index)))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.norm2(self.conv2(x, edge_index))


class Classifier(nn.Module):
    def __init__(self, embedding=64, edge_dim=35, hidden=192, dropout=0.25):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding * 4 + edge_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 96), nn.ReLU(), nn.Dropout(dropout), nn.Linear(96, 1))

    def forward(self, z, edges, attr):
        s, d = z[edges[0]], z[edges[1]]
        return self.network(torch.cat([s, d, (s - d).abs(), s * d, attr], dim=1)).squeeze(-1)


def clean(df):
    return df.replace([np.inf, -np.inf], np.nan).fillna(0)


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    nodes = pd.read_parquet(DATA / "nodes.parquet")
    columns = ["src", "dst", "is_laundering", *EDGE_FEATURES]
    train = pd.read_parquet(DATA / "train_edges.parquet", columns=columns)
    val = pd.read_parquet(DATA / "validation_edges.parquet", columns=columns)

    node_df = clean(nodes[NODE_FEATURES]).copy()
    for c in LOG_NODE_COLUMNS:
        node_df[c] = np.log1p(node_df[c].clip(lower=0))
    x = torch.from_numpy(StandardScaler().fit_transform(node_df).astype(np.float32)).to(device)
    edge_scaler = StandardScaler()
    train_attr = edge_scaler.fit_transform(clean(train[EDGE_FEATURES])).astype(np.float32)
    val_attr = torch.from_numpy(edge_scaler.transform(clean(val[EDGE_FEATURES])).astype(np.float32))

    edge_index = torch.from_numpy(train[["src", "dst"]].to_numpy().T.astype(np.int64)).to(device)
    val_edges = torch.from_numpy(val[["src", "dst"]].to_numpy().T.astype(np.int64))
    y = train["is_laundering"].to_numpy()
    val_y = val["is_laundering"].to_numpy()

    positive = np.where(y == 1)[0]
    negative = rng.choice(np.where(y == 0)[0], size=len(positive) * NEGATIVE_RATIO, replace=False)
    chosen = np.concatenate([positive, negative])
    rng.shuffle(chosen)
    sup_edges = edge_index[:, torch.from_numpy(chosen).to(device)]
    sup_attr = torch.from_numpy(train_attr[chosen]).to(device)
    sup_y = torch.from_numpy(y[chosen].astype(np.float32)).to(device)

    encoder, classifier = Encoder(x.shape[1]).to(device), Classifier().to(device)
    params = [*encoder.parameters(), *classifier.parameters()]
    optimizer = torch.optim.AdamW(params, lr=5e-4, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(NEGATIVE_RATIO)], device=device))

    best, best_epoch, best_probs, waited, started = -1.0, 0, None, 0, time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        encoder.train(), classifier.train()
        optimizer.zero_grad()
        loss = loss_fn(classifier(encoder(x, edge_index), sup_edges, sup_attr), sup_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        optimizer.step()

        encoder.eval(), classifier.eval()
        with torch.no_grad():
            z = encoder(x, edge_index)
            # Validation is scored in chunks to fit in 8 GB of graphics memory.
            probs = torch.cat([
                torch.sigmoid(classifier(z, e.to(device), a.to(device))).cpu()
                for e, a in zip(val_edges.split(100_000, dim=1), val_attr.split(100_000))]).numpy()
        pr = average_precision_score(val_y, probs)
        print(f"epoch {epoch:02d} loss {loss.item():.4f} val PR {pr:.6f}", flush=True)

        if pr > best + 1e-7:
            best, best_epoch, best_probs, waited = pr, epoch, probs, 0
            OUT.mkdir(parents=True, exist_ok=True)
            torch.save({"encoder": encoder.state_dict(), "classifier": classifier.state_dict()}, OUT / "model.pt")
        else:
            waited += 1
            if waited >= PATIENCE:
                break

    result = {
        "val_pr_auc": float(best), "val_roc_auc": float(roc_auc_score(val_y, best_probs)),
        "best_epoch": best_epoch, "seed": SEED, "minutes": round((time.time() - started) / 60, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
    }
    report = Path(f"docs/experiments/graph/{date.today()}_graphsage_v0_repro.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        "# GraphSAGE v0 rerun (validation only, synthetic data)\n\n"
        "Colab notebook reported: PR-AUC 0.0923, ROC-AUC 0.9599, best epoch 45 (no torch seed was set).\n\n"
        f"```\n{json.dumps(result, indent=2)}\n```\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
