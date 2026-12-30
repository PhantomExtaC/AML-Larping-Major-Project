from typing import Any, Protocol, runtime_checkable

from backend.core.schemas import GraphScore, Subgraph, TransactionEvent


@runtime_checkable
class GraphScorer(Protocol):
    """What any graph model must offer to the rest of the system."""

    model_version: str

    def score(self, subgraph: Subgraph, event: TransactionEvent, context: Any = None) -> GraphScore: ...

    def model_info(self) -> dict: ...

    def healthcheck(self) -> bool: ...
