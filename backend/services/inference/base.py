from typing import List, Protocol, runtime_checkable

import numpy as np

from backend.core.schemas import FeatureRow
from backend.services.features.feature_contract import FeatureContract


@runtime_checkable
class TabularScorer(Protocol):
    """What any tabular model must offer to the rest of the system."""

    model_version: str
    contract: FeatureContract

    def model_info(self) -> dict: ...

    def score_rows(self, rows: List[FeatureRow]) -> np.ndarray: ...

    def predict_margin(self, rows: List[FeatureRow]) -> np.ndarray: ...

    def predict_contribs(self, matrix: np.ndarray) -> np.ndarray:
        """One column per feature plus a final base value, in log-odds."""
        ...
