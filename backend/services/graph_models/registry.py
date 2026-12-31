from pathlib import Path

import yaml

from backend.services.graph_models.base import GraphScorer
from backend.services.graph_models.null_scorer import NullScorer

BACKEND = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = BACKEND / "configs/graph_model.yaml"
BUNDLES = BACKEND.parent / "research/models/graph"


def load_graph_scorer(config_path: Path | None = None) -> GraphScorer:
    config = yaml.safe_load((config_path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    name = config["active_model"]
    if name in (None, "null"):
        return NullScorer()
    if not (BUNDLES / name / "manifest.json").exists():
        raise ValueError(f"Unknown graph model: {name}")
    # Imported here so that the null scorer works without PyTorch.
    from backend.services.graph_models.loader import load_graph_model

    return load_graph_model(BUNDLES / name)

