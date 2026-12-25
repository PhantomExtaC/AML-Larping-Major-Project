import json
from pathlib import Path

import yaml

from backend.services.features.feature_contract import FeatureContract
from backend.services.inference.base import TabularScorer
from backend.services.inference.model_loader import load_xgboost_model
from backend.services.inference.xgboost_scorer import XGBoostScorer

BASE_DIR = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = BASE_DIR / "backend/configs/tabular_model.yaml"


def _load_xgboost(model_dir: Path, contract: FeatureContract) -> TabularScorer:
    scorer = XGBoostScorer(load_xgboost_model(model_dir / "model.json", contract), contract)
    manifest = model_dir / "manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        scorer.feature_version = data.get("feature_version", scorer.feature_version)
    return scorer


FAMILIES = {"xgboost": _load_xgboost}


def load_tabular_scorer(
    config_path: Path | None = None, contract: FeatureContract | None = None
) -> TabularScorer:
    config = yaml.safe_load((config_path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    family = config["family"]
    if family not in FAMILIES:
        raise ValueError(f"Unknown model family: {family}. Known: {sorted(FAMILIES)}")

    model_dir = BASE_DIR / "research/models" / config["active_model"]
    return FAMILIES[family](model_dir, contract or FeatureContract())
