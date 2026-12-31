import json
from pathlib import Path

import pytest

from backend.core.config import get_settings
from backend.services.inference.model_policy import resolve_model_policy
from backend.services.inference.risk_policy import RiskPolicy


ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "research/models/baseline"


@pytest.fixture
def fallback():
    config = get_settings().risk_policy
    assert config is not None
    return config.model_copy(deep=True)


def test_xgboost_preserves_existing_policy(fallback):
    config, source = resolve_model_policy(
        MODELS / "xgboost_f4_v1",
        fallback,
    )

    assert source == "xgboost_fallback"
    assert config == fallback
    assert config is not fallback

    assert (
        RiskPolicy(config).threshold_version
        == RiskPolicy(fallback).threshold_version
    )


def test_lightgbm_reads_manifest_thresholds(fallback):
    config, source = resolve_model_policy(
        MODELS / "lightgbm_f4_v2",
        fallback,
    )

    assert source == "manifest"
    assert config.alert_threshold == 0.22101251344477574
    assert config.escalation_threshold == 0.0021583749418088204

    assert (
        config.investigation_budget_per_10k
        == fallback.investigation_budget_per_10k
    )

    assert config.max_queue_depth == fallback.max_queue_depth


def test_lightgbm_decision_boundaries(fallback):
    config, _ = resolve_model_policy(
        MODELS / "lightgbm_f4_v2",
        fallback,
    )

    policy = RiskPolicy(config)

    below = policy.process_decision(
        1, config.escalation_threshold / 2, "v2", "f4_v1", 1.0
    )

    escalation = policy.process_decision(
        2, config.escalation_threshold, "v2", "f4_v1", 1.0
    )

    alert = policy.process_decision(
        3, config.alert_threshold, "v2", "f4_v1", 1.0
    )

    assert not below.escalation_required
    assert escalation.escalation_required
    assert escalation.decision == "monitor"
    assert alert.decision == "alert"
    assert alert.risk_band == "critical"


def test_missing_manifest_uses_fallback(tmp_path, fallback):
    config, source = resolve_model_policy(tmp_path, fallback)

    assert source == "xgboost_fallback"
    assert config == fallback


@pytest.mark.parametrize(
    "thresholds",
    [
        {},
        {"alert": 0.1, "escalation": 0.5},
        {"alert": 1.5, "escalation": 0.1},
        {"alert": "invalid", "escalation": 0.1},
    ],
)
def test_invalid_thresholds_rejected(
    tmp_path, fallback, thresholds
):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"thresholds": thresholds}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        resolve_model_policy(tmp_path, fallback)


@pytest.mark.parametrize(
    "name,family,source,alert,escalation",
    [
        (
            "xgboost_f4_v1",
            "xgboost",
            "xgboost_fallback",
            0.95896,
            0.03219,
        ),
        (
            "lightgbm_f4_v2",
            "lightgbm",
            "manifest",
            0.22101251344477574,
            0.0021583749418088204,
        ),
    ],
)
def test_runtime_loads_matching_policy(
    tmp_path, name, family, source, alert, escalation
):
    from backend.services.inference.registry import load_tabular_runtime

    config = tmp_path / "tabular_model.yaml"

    config.write_text(
        f"active_model: baseline/{name}\n",
        encoding="utf-8",
    )

    runtime = load_tabular_runtime(config)

    assert runtime.model_dir.name == name
    assert runtime.scorer.model_info()["family"] == family
    assert runtime.threshold_source == source
    assert runtime.policy.config.alert_threshold == alert
    assert runtime.policy.config.escalation_threshold == escalation
