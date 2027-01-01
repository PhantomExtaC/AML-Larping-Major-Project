from dataclasses import dataclass
from typing import Literal, Protocol

from backend.core.schemas import FeatureRow, TransactionEvent


@dataclass(frozen=True, slots=True)
class RuleHit:
    rule_id: str
    evidence: dict[str, float | str]
    family: Literal["feature", "graph"] = "feature"
    typology: str | None = None


@dataclass(frozen=True, slots=True)
class RuleContext:
    feature_row: FeatureRow


class RuleScorer(Protocol):
    """Common interface for feature and graph rules."""

    def check(
        self,
        event: TransactionEvent,
        context: RuleContext,
    ) -> list[RuleHit]:
        ...
