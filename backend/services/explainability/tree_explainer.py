from typing import Any

from backend.core.schemas import FeatureRow, ShapExplanation, TransactionEvent
from backend.services.explainability.shap_service import ShapService


class TreeShapExplainer:
    """Adapts ShapService to the Explainer protocol."""

    def __init__(self, service: ShapService):
        self.service = service

    def explain(
        self, event: TransactionEvent | None, feature_row: FeatureRow, context: Any = None
    ) -> ShapExplanation:
        return self.service.explain(feature_row)
