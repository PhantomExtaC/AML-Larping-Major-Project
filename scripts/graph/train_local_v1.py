"""Train on training edges, choose the model on a validation sample. The test split is never read."""
import json
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from backend.services.graph_models.architectures import ARCHITECTURES
from backend.services.graph_models.node_features import local_node_table, ordered
from backend.services.investigation.graph_builder import build_subgraph
from backend.services.investigation.temporal_graph_store import Edge, TemporalGraphStore

sys.path.insert(0, "scripts/train")
import reproduce_graphsage_v0 as v0  # noqa: E402  (feature names only)

SEED, NEGATIVES_PER_POSITIVE, VAL_NEGATIVES, BATCH, EPOCHS, PATIENCE = 42, 20, 40_000, 256, 40, 6
OUT = Path("research/models/graph/graphsage_edge/v1-local")
RESULTS = Path("results/modules/graph")
ZERO = {n: 0.0 for n in v0.NODE_FEATURES}


def load(name):
    columns = ["transaction_id", "timestamp", "sender_id", "receiver_id", "is_laundering", *v0.EDGE_FEATURES]
    df = pd.read_parquet(v0.DATA / name, columns=columns)
    if not isinstance(df["timestamp"].iloc[0], str):
        df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return df


def fill_store(frames):
    store = TemporalGraphStore()
    for df in frames:
        amounts = np.expm1(df["amount_paid_log"].to_numpy())
        for t, s, d, a, i in zip(df["timestamp"], df["sender_id"], df["receiver_id"], amounts, df["transaction_id"]):
            edge = Edge(t, s, d, float(a), int(i))
            store.outgoing[s].append(edge)
            store.incoming[d].append(edge)
    for side in (store.outgoing, store.incoming):
        for edges in side.values():
            edges.sort()
    return store


def make_samples(store, df, label):
    attrs = np.nan_to_num(df[v0.EDGE_FEATURES].to_numpy(np.float64), posinf=0.0, neginf=0.0)
    samples, started = [], time.time()
    for n, (row, attr) in enumerate(zip(df.itertuples(index=False), attrs)):
        graph = build_subgraph(store, row.sender_id, row.receiver_id, row.timestamp)
        accounts = [node.account_id for node in graph.nodes]
        index = {a: i for i, a in enumerate(accounts)}
        table = local_node_table(graph)
        x = np.array([ordered(table.get(a, ZERO), v0.NODE_FEATURES) for a in accounts], dtype=np.float32)
        edges = np.array([[index[e.src] for e in graph.edges], [index[e.dst] for e in graph.edges]],
                         dtype=np.int64).reshape(2, -1)
        samples.append((x, edges, (index[row.sender_id], index[row.receiver_id]), attr, row.is_laundering))
        if n % 5000 == 0:
            print(f"  {label}: {n}/{len(df)} subgraphs, {time.time() - started:.0f}s", flush=True)
    return samples


def scale_nodes(x, mean, std):
    x = x.astype(np.float64).copy()
    for i, name in enumerate(v0.NODE_FEATURES):
        if name in v0.LOG_NODE_COLUMNS:
            x[:, i] = np.log1p(np.clip(x[:, i], 0, None))
    return ((x - mean) / std).astype(np.float32)


def batch(samples, device):
    """Join several small graphs into one large disconnected graph."""
    xs, edges, targets, offset = [], [], [], 0
    for x, e, (s, d), _, _ in samples:
        xs.append(x)
        edges.append(e + offset)
        targets.append((s + offset, d + offset))
        offset += len(x)
    return (torch.from_numpy(np.concatenate(xs)).to(device),
            torch.from_numpy(np.concatenate(edges, axis=1)).to(device),
            torch.tensor(targets).T.to(device),
            torch.from_numpy(np.stack([s[3] for s in samples]).astype(np.float32)).to(device))


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.time()
    print("device:", device, "- loading edges")
    train, val = load("train_edges.parquet"), load("validation_edges.parquet")
    store = fill_store([train, val])  # every lookup is strictly before the target's time

    positives = train[train["is_laundering"] == 1]
    negatives = train[train["is_laundering"] == 0]
    negatives = negatives.sample(min(len(negatives), len(positives) * NEGATIVES_PER_POSITIVE), random_state=SEED)
    chosen = pd.concat([positives, negatives])
    val_pos = val[val["is_laundering"] == 1]
    val_neg_all = val[val["is_laundering"] == 0]
    val_neg = val_neg_all.sample(min(len(val_neg_all), VAL_NEGATIVES), random_state=SEED)
    val_chosen = pd.concat([val_pos, val_neg])
    # Each sampled negative stands for many, so PR-AUC estimates the full validation split.
    weights = np.r_[np.ones(len(val_pos)), np.full(len(val_neg), len(val_neg_all) / len(val_neg))]

    train_s = make_samples(store, chosen, "train")
    val_s = make_samples(store, val_chosen, "validation")

    all_nodes = np.concatenate([s[0] for s in train_s]).astype(np.float64)
    for i, name in enumerate(v0.NODE_FEATURES):
        if name in v0.LOG_NODE_COLUMNS:
            all_nodes[:, i] = np.log1p(np.clip(all_nodes[:, i], 0, None))
    node_mean, node_std = all_nodes.mean(0), np.where(all_nodes.std(0) > 0, all_nodes.std(0), 1.0)
    all_attr = np.stack([s[3] for s in train_s])
    edge_mean, edge_std = all_attr.mean(0), np.where(all_attr.std(0) > 0, all_attr.std(0), 1.0)

    def prepare(samples):
        return [(scale_nodes(x, node_mean, node_std), e, t, ((a - edge_mean) / edge_std).astype(np.float32), y)
                for x, e, t, a, y in samples]

    train_s, val_s = prepare(train_s), prepare(val_s)
    val_y = np.array([s[4] for s in val_s])

    model = ARCHITECTURES["graphsage_edge_v1"](12, 35, 96, 64, [192, 96]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(NEGATIVES_PER_POSITIVE ** 0.5, device=device))

    best, best_epoch, waited, history = -1.0, 0, 0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = rng.permutation(len(train_s))
        total = 0.0
        for start in range(0, len(order), BATCH):
            group = [train_s[i] for i in order[start:start + BATCH]]
            target = torch.tensor([s[4] for s in group], dtype=torch.float32, device=device)
            optimizer.zero_grad()
            loss = loss_fn(model(*batch(group, device)), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.item() * len(group)
        model.eval()
        with torch.no_grad():
            probs = np.concatenate([torch.sigmoid(model(*batch(val_s[i:i + BATCH], device))).cpu().numpy()
                                    for i in range(0, len(val_s), BATCH)])
        pr = average_precision_score(val_y, probs, sample_weight=weights)
        history.append((epoch, total / len(train_s), pr))
        print(f"epoch {epoch:02d} loss {total / len(train_s):.4f} estimated val PR {pr:.4f}", flush=True)
        if pr > best + 1e-6:
            best, best_epoch, waited = pr, epoch, 0
            state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break

    model.load_state_dict(state)
    model.cpu().eval()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(state, OUT / "weights.pt")
    x, edges, targets, attr = batch(val_s[:8], "cpu")
    with torch.no_grad():
        expected = torch.sigmoid(model(x, edges, targets, attr))
    (OUT / "parity_fixture.json").write_text(json.dumps({
        "x": x.tolist(), "edge_index": edges.tolist(), "targets": targets.tolist(),
        "target_attr": attr.tolist(), "expected": expected.tolist()}), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps({
        "model_name": "graphsage_edge", "version": "v1-local", "architecture": "graphsage_edge_v1",
        "framework_versions": {"torch": torch.__version__},
        "hidden_dim": 96, "embedding_dim": 64, "classifier_dims": [192, 96],
        "node_feature_names": v0.NODE_FEATURES, "edge_feature_names": v0.EDGE_FEATURES,
        "log_node_features": v0.LOG_NODE_COLUMNS,
        "node_scaling": {"mean": node_mean.tolist(), "scale": node_std.tolist()},
        "edge_scaling": {"mean": edge_mean.tolist(), "scale": edge_std.tolist()},
        "node_feature_mode": "subgraph_local",
        "training": {"split": "train", "seed": SEED, "best_epoch": best_epoch,
                     "negatives_per_positive": NEGATIVES_PER_POSITIVE},
        "reported_metrics": {"val_pr_auc_estimated": float(best)},
    }, indent=2) + "\n", encoding="utf-8")

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    cold = float(np.mean([s[1].shape[1] == 0 for s in val_s]))
    (RESULTS / "runs").mkdir(parents=True, exist_ok=True)
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history, columns=["epoch", "train_loss", "val_pr_auc_estimated"]).to_csv(
        RESULTS / "tables/v1_local_training.csv", index=False)
    (RESULTS / f"runs/{date.today()}_v1-local.md").write_text(
        f"# v1-local run\n\n- commit: {commit}\n- seed: {SEED}\n- command: python scripts/graph/train_local_v1.py\n"
        f"- training subgraphs: {len(train_s)}\n- validation sample: {len(val_pos)} positives, {len(val_neg)} negatives\n"
        f"- best epoch: {best_epoch}\n- estimated validation PR-AUC: {best:.4f}\n"
        f"- validation targets with no history: {cold:.1%}\n- minutes: {(time.time() - started) / 60:.1f}\n\n"
        "The PR-AUC is estimated by reweighting sampled negatives. Synthetic data.\n", encoding="utf-8")
    print(f"best estimated val PR {best:.4f} at epoch {best_epoch}; bundle in {OUT}")


if __name__ == "__main__":
    main()
