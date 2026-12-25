import hashlib
from pathlib import Path
from typing import List

import lightgbm as lgb
import numpy as np

from backend.core.schemas import FeatureRow
from backend.services.features.feature_contract import FeatureContract


class LightGBMScorer:
    feature_version = "f4_v1"

    def __init__(self, model_file: Path, contract: FeatureContract):
        self.booster = lgb.Booster(model_file=str(model_file))
        if self.booster.feature_name() != contract.feature_names:
            raise ValueError("Model features do not match the feature contract")
        self.contract = contract
        self.model_version = f"{model_file.parent.name}-{hashlib.sha256(model_file.read_bytes()).hexdigest()[:12]}"

    def model_info(self) -> dict:
        return {
            "family": "lightgbm",
            "model_version": self.model_version,
            "feature_version": self.feature_version,
            "n_features": len(self.contract.feature_names),
        }

    def score_rows(self, rows: List[FeatureRow]) -> np.ndarray:
        if not rows:
            return np.array([], dtype=np.float32)
        return self.booster.predict(self.contract.to_matrix(rows))

    def predict_margin(self, rows: List[FeatureRow]) -> np.ndarray:
        if not rows:
            return np.array([], dtype=np.float32)
        return self.booster.predict(self.contract.to_matrix(rows), raw_score=True)

    def predict_contribs(self, matrix: np.ndarray) -> np.ndarray:
        return self.booster.predict(matrix, pred_contrib=True)
