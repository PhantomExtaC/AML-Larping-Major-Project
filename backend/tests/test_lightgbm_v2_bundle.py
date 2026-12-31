import numpy as np

from backend.core.schemas import FeatureRow
from backend.services.explainability.shap_service import ShapService
from backend.services.inference.registry import load_tabular_scorer


def test_lightgbm_v2_bundle_and_explanation(tmp_path):
    config = tmp_path / "tabular_model.yaml"

    config.write_text(
        "active_model: baseline/lightgbm_f4_v2\n",
        encoding="utf-8",
    )

    scorer = load_tabular_scorer(config)

    assert scorer.model_info()["family"] == "lightgbm"
    assert scorer.model_info()["feature_version"] == "f4_v1"
    assert len(scorer.contract.feature_names) == 132

    row = FeatureRow(
        transaction_id=1001,
        features={
            "amount_paid": 100.5,
            "payment_format": "ACH",
            "payment_currency": "US Dollar",
            "receiving_currency": "US Dollar",
        },
    )

    score = scorer.score_rows([row])[0]
    margin = scorer.predict_margin([row])[0]

    explanation = ShapService(scorer).explain(row)

    assert np.isfinite(score)
    assert 0 <= score <= 1

    np.testing.assert_allclose(
        explanation.margin,
        margin,
        atol=1e-4,
        rtol=1e-5,
    )

    assert len(explanation.grouped_categorical) == 3
