from typing import List, Protocol, runtime_checkable

import numpy as np

from backend.core.schemas import FeatureRow


@runtime_checkable
class TabularScorer(Protocol):
    """What any tabular model must offer to the rest of the system."""

    model_version: str

    def model_info(self) -> dict: ...

    def score_rows(self, rows: List[FeatureRow]) -> np.ndarray: ...

    def predict_margin(self, rows: List[FeatureRow]) -> np.ndarray: ...
