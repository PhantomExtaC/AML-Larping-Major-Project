import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from backend.core.config import get_settings
from backend.services.features.feature_contract import FeatureContract
from backend.services.inference.base import TabularScorer
from backend.services.inference.lightgbm_scorer import LightGBMScorer
from backend.services.inference.model_loader import load_xgboost_model
from backend.services.inference.model_policy import resolve_model_policy
from backend.services.inference.risk_policy import RiskPolicy
from backend.services.inference.xgboost_scorer import XGBoostScorer


BASE_DIR = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = BASE_DIR / "backend/configs/tabular_model.yaml"


@dataclass(frozen=True)
class TabularRuntime:
    scorer: TabularScorer
    policy: RiskPolicy
    threshold_source: str
    model_dir: Path


def _with_manifest(
    scorer: TabularScorer,
    model_dir: Path,
) -> TabularScorer:
    manifest = model_dir / "manifest.json"

    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        scorer.feature_version = data.get(
            "feature_version", scorer.feature_version
        )

    return scorer


def _load_xgboost(
    model_dir: Path,
    contract: FeatureContract,
) -> TabularScorer:
    scorer = XGBoostScorer(
        load_xgboost_model(model_dir / "model.json", contract),
        contract,
    )

    return _with_manifest(scorer, model_dir)


def _load_lightgbm(
    model_dir: Path,
    contract: FeatureContract,
) -> TabularScorer:
    scorer = LightGBMScorer(
        model_dir / "model.txt",
        contract,
    )

    return _with_manifest(scorer, model_dir)


FAMILIES = {
    "xgboost": _load_xgboost,
    "lightgbm": _load_lightgbm,
}


def _resolve_selection(
    config_path: Path | None = None,
) -> tuple[Path, str]:
    config = yaml.safe_load(
        (config_path or DEFAULT_CONFIG).read_text(encoding="utf-8")
    )

    model_dir = BASE_DIR / "research/models" / config["active_model"]

    family = config.get("family") or (
        "lightgbm" if (model_dir / "model.txt").exists() else "xgboost"
    )

    if family not in FAMILIES:
        raise ValueError(
            f"Unknown model family: {family}. Known: {sorted(FAMILIES)}"
        )

    return model_dir, family


def load_tabular_scorer(
    config_path: Path | None = None,
    contract: FeatureContract | None = None,
) -> TabularScorer:
    model_dir, family = _resolve_selection(config_path)

    return FAMILIES[family](
        model_dir,
        contract or FeatureContract(),
    )


def load_tabular_runtime(
    config_path: Path | None = None,
    contract: FeatureContract | None = None,
) -> TabularRuntime:
    model_dir, family = _resolve_selection(config_path)

    fallback = get_settings().risk_policy

    if fallback is None:
        raise ValueError("Risk policy configuration is missing.")

    policy_config, source = resolve_model_policy(
        model_dir,
        fallback,
    )

    scorer = FAMILIES[family](
        model_dir,
        contract or FeatureContract(),
    )

    return TabularRuntime(
        scorer=scorer,
        policy=RiskPolicy(policy_config),
        threshold_source=source,
        model_dir=model_dir,
    )
