from typing import Any

from backend.core.schemas import GraphAvailability, GraphScore, Subgraph, TransactionEvent


class NullScorer:
    """Used when no graph model is loaded. It never invents a score."""

    model_version = "null"

    def score(self, subgraph: Subgraph, event: TransactionEvent, context: Any = None) -> GraphScore:
        return GraphScore(
            score=None,
            availability=GraphAvailability.UNAVAILABLE_COLD_START,
            model_version=self.model_version,
            details={"reason": "no graph model loaded"},
        )

    def model_info(self) -> dict:
        return {"family": "null", "model_version": self.model_version}

    def healthcheck(self) -> bool:
        return True
