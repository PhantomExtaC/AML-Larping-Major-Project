import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from backend.core.schemas import GraphAvailability, GraphScore, Subgraph, TransactionEvent
from backend.services.graph_models.architectures import ARCHITECTURES
from backend.services.graph_models.manifest import Manifest
from backend.services.graph_models.node_features import local_node_features, ordered

ROOT = Path(__file__).resolve().parents[3]
TOLERANCE = 1e-4


class BundleScorer:
    def __init__(self, manifest: Manifest, model: torch.nn.Module, static_table: dict | None):
        self.manifest, self.model, self.static_table = manifest, model, static_table
        self.model_version = f"{manifest.model_name}/{manifest.version}"

    def model_info(self) -> dict:
        return {"family": self.manifest.architecture, "model_version": self.model_version,
                "node_feature_mode": self.manifest.node_feature_mode}

    def healthcheck(self) -> bool:
        return True

    def _scale(self, rows, scaling, names, log_names=()):
        values = np.nan_to_num(np.array(rows, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        for i, name in enumerate(names):
            if name in log_names:
                values[:, i] = np.log1p(np.clip(values[:, i], 0, None))
        return torch.tensor((values - scaling.mean) / scaling.scale, dtype=torch.float32)

    def score(self, subgraph: Subgraph, event: TransactionEvent, context: Any = None) -> GraphScore:
        """context must hold {"edge_features": {...}} for the transaction being scored."""
        m = self.manifest
        # Only edges strictly before this transaction may be used.
        past = [e for e in subgraph.edges if e.timestamp < event.timestamp]
        graph = subgraph.model_copy(update={"edges": past})
        active = {a for e in past for a in (e.src, e.dst)}
        known = [a for a in (event.sender_id, event.receiver_id) if a in active]
        if not known:
            return GraphScore(score=None, availability=GraphAvailability.UNAVAILABLE_COLD_START,
                              model_version=self.model_version, details={"reason": "no history"})

        accounts = sorted(active | {event.sender_id, event.receiver_id})
        index = {a: i for i, a in enumerate(accounts)}
        zero = {n: 0.0 for n in m.node_feature_names}
        rows = [
            ordered(local_node_features(graph, a) if self.static_table is None
                    else self.static_table.get(a, zero), m.node_feature_names)
            for a in accounts
        ]
        x = self._scale(rows, m.node_scaling, m.node_feature_names, m.log_node_features)
        attr = self._scale([ordered(context["edge_features"], m.edge_feature_names)],
                           m.edge_scaling, m.edge_feature_names)
        edge_index = torch.tensor([[index[e.src] for e in past], [index[e.dst] for e in past]])
        target = torch.tensor([[index[event.sender_id]], [index[event.receiver_id]]])
        with torch.no_grad():
            score = torch.sigmoid(self.model(x, edge_index, target, attr)).item()
        availability = (GraphAvailability.AVAILABLE if len(known) == 2
                        else GraphAvailability.PARTIALLY_AVAILABLE)
        return GraphScore(score=score, availability=availability, model_version=self.model_version,
                          details={"accounts": len(accounts), "edges": len(past)})


def check_parity(model: torch.nn.Module, fixture: dict) -> float:
    with torch.no_grad():
        got = torch.sigmoid(model(
            torch.tensor(fixture["x"], dtype=torch.float32), torch.tensor(fixture["edge_index"]),
            torch.tensor(fixture["targets"]), torch.tensor(fixture["target_attr"], dtype=torch.float32)))
    return float(np.max(np.abs(got.numpy() - np.array(fixture["expected"]))))


def build_model(manifest: Manifest, weights: Path) -> torch.nn.Module:
    if manifest.architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {manifest.architecture}")
    model = ARCHITECTURES[manifest.architecture](
        len(manifest.node_feature_names), len(manifest.edge_feature_names),
        manifest.hidden_dim, manifest.embedding_dim, manifest.classifier_dims)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def load_static_table(manifest: Manifest) -> dict | None:
    if manifest.node_feature_mode != "train_static_aggregates":
        return None
    import polars as pl

    df = pl.read_parquet(ROOT / manifest.static_node_feature_table,
                         columns=["account_id", *manifest.node_feature_names])
    return {row.pop("account_id"): row for row in df.iter_rows(named=True)}


def load_graph_model(directory: Path) -> BundleScorer:
    directory = Path(directory)
    if not (directory / "manifest.json").exists():
        raise ValueError(f"No bundle at {directory}")
    manifest = Manifest.model_validate_json((directory / "manifest.json").read_text(encoding="utf-8"))
    trained = manifest.framework_versions.get("torch", "")
    if trained.split(".")[0] != torch.__version__.split(".")[0]:
        warnings.warn(f"Bundle made with torch {trained}, running {torch.__version__}")
    model = build_model(manifest, directory / "weights.pt")
    fixture = json.loads((directory / "parity_fixture.json").read_text(encoding="utf-8"))
    difference = check_parity(model, fixture)
    if difference > TOLERANCE:
        raise ValueError(f"Parity check failed: difference {difference}")
    return BundleScorer(manifest, model, load_static_table(manifest))
