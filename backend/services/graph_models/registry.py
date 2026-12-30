from pathlib import Path

import yaml

from backend.services.graph_models.base import GraphScorer
from backend.services.graph_models.null_scorer import NullScorer

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/graph_model.yaml"

# Real models are added here as they are packaged (card T2).
MODELS = {"null": NullScorer}


def load_graph_scorer(config_path: Path | None = None) -> GraphScorer:
    config = yaml.safe_load((config_path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    name = config["active_model"]
    if name not in MODELS:
        raise ValueError(f"Unknown graph model: {name}. Known: {sorted(MODELS)}")
    return MODELS[name]()
