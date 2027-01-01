from pathlib import Path

import numpy as np
import xgboost as xgb

from backend.services.inference.model_loader import load_xgboost_model

MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "research/models/baseline/xgboost_f4_v1/model.json"
)


def test_loader_uses_best_xgboost_iteration():
    original = xgb.Booster()
    original.load_model(MODEL_PATH)

    selected_rounds = original.best_iteration + 1

    loaded = load_xgboost_model(MODEL_PATH)

    assert loaded.booster.num_boosted_rounds() == selected_rounds
    assert loaded.booster.feature_names == original.feature_names

    rng = np.random.default_rng(42)

    matrix = rng.random(
        (8, len(loaded.contract.feature_names))
    ).astype(np.float32)

    dmatrix = xgb.DMatrix(
        matrix,
        feature_names=loaded.contract.feature_names,
        missing=np.nan,
    )

    expected = original.predict(
        dmatrix,
        iteration_range=(0, selected_rounds),
    )

    actual = loaded.booster.predict(dmatrix)

    np.testing.assert_allclose(
        actual, expected, rtol=1e-6, atol=1e-7
    )

    expected_margin = original.predict(
        dmatrix,
        iteration_range=(0, selected_rounds),
        output_margin=True,
    )

    actual_margin = loaded.booster.predict(
        dmatrix,
        output_margin=True,
    )

    np.testing.assert_allclose(
        actual_margin, expected_margin, rtol=1e-6, atol=1e-6
    )

    contribs = loaded.booster.predict(
        dmatrix,
        pred_contribs=True,
    )

    np.testing.assert_allclose(
        contribs.sum(axis=1),
        actual_margin,
        rtol=1e-5,
        atol=1e-4,
    )


def test_loader_without_early_stopping(tmp_path):
    original = xgb.Booster()
    original.load_model(MODEL_PATH)

    small_model = original[:2]
    small_model.set_attr(
        best_iteration=None,
        best_score=None,
    )

    path = tmp_path / "model.json"
    small_model.save_model(path)

    loaded = load_xgboost_model(path)

    assert loaded.booster.num_boosted_rounds() == 2
