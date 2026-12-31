import json
import math
from pathlib import Path

from backend.core.config import RiskPolicyConfig


def resolve_model_policy(
    model_dir: Path,
    fallback: RiskPolicyConfig,
) -> tuple[RiskPolicyConfig, str]:
    """Resolve decision thresholds for the selected tabular model."""

    manifest_path = model_dir / "manifest.json"

    if not manifest_path.exists():
        return fallback.model_copy(deep=True), "xgboost_fallback"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    if "thresholds" not in manifest:
        return fallback.model_copy(deep=True), "xgboost_fallback"

    thresholds = manifest["thresholds"]

    if not isinstance(thresholds, dict):
        raise ValueError("Invalid model thresholds.")

    alert = thresholds.get("alert")
    escalation = thresholds.get("escalation")

    for value in (alert, escalation):
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
        ):
            raise ValueError("Invalid model thresholds.")

    if not 0 <= escalation < alert <= 1:
        raise ValueError("Invalid model threshold ordering.")

    config = fallback.model_dump()

    config["alert_threshold"] = alert
    config["escalation_threshold"] = escalation

    config["borderline_band"] = {
        "low": escalation,
        "high": escalation,
    }

    config["risk_bands"] = {
        "low": escalation,
        "medium": escalation,
        "high": (escalation + alert) / 2,
        "critical": alert,
    }

    return RiskPolicyConfig.model_validate(config), "manifest"
