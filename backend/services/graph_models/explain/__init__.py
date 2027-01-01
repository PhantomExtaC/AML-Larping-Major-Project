from pathlib import Path

import yaml

from backend.services.graph_models.explain.graph_evidence import GraphEvidenceExplainer

EXPLAINERS = {"graph_evidence": GraphEvidenceExplainer}
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs/graph_model.yaml"


def load_graph_explainer(config_path: Path | None = None):
    config = yaml.safe_load((config_path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    return EXPLAINERS[config.get("explainer", "graph_evidence")]()
