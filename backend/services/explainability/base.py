from typing import Any, Protocol, runtime_checkable

from backend.core.schemas import FeatureRow, ShapExplanation, TransactionEvent


@runtime_checkable
class Explainer(Protocol):
    def explain(
        self, event: TransactionEvent | None, feature_row: FeatureRow, context: Any = None
    ) -> ShapExplanation: ...
