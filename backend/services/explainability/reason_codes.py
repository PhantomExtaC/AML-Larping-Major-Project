from pathlib import Path
from typing import List

import yaml

from backend.core.schemas import ShapExplanation
from backend.services.explainability.labels import feature_label
from backend.services.explainability.shap_service import ShapService

CODES = yaml.safe_load((Path(__file__).parent / "reason_codes.yaml").read_text(encoding="utf-8"))


def reason_codes(explanation: ShapExplanation, service: ShapService, limit: int = 3) -> List[dict]:
    """Codes for the factors that raised the score, strongest first."""
    lookup = {
        feature_label(name, service.labels, service.contract): code
        for code, entry in CODES.items()
        for name in entry["features"]
        if name in service.feature_names
    }
    totals: dict = {}
    for item in explanation.top_positive:
        code = lookup.get(item.feature_name)
        if code and item.shap_value > 0:
            totals[code] = totals.get(code, 0.0) + item.shap_value

    ranked = sorted(totals, key=totals.get, reverse=True)[:limit]
    return [{"code": code, "text": CODES[code]["text"]} for code in ranked]
