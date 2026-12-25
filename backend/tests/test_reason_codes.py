from backend.core.schemas import FeatureContribution, ShapExplanation
from backend.services.explainability.reason_codes import CODES, reason_codes
from backend.services.explainability.shap_service import ShapService
from backend.services.inference.registry import load_tabular_scorer


def test_every_listed_feature_exists():
    names = set(load_tabular_scorer().contract.feature_names)

    assert [f for c in CODES.values() for f in c["features"] if f not in names] == []


def test_at_most_three_codes_strongest_first():
    service = ShapService(load_tabular_scorer())
    wanted = ["sender_receiver_prior_tx_count", "sender_observed_age_hours",
              "sender_unique_receivers_24h", "amount_paid_log"]
    items = [
        FeatureContribution(feature_name=service._get_display_name(n), feature_value=1.0, shap_value=v)
        for n, v in zip(wanted, [0.1, 0.4, 0.3, 0.2])
    ]
    explanation = ShapExplanation(
        base_value=0, margin=1, top_positive=items, top_negative=[], grouped_categorical={}, metadata={},
    )

    codes = [c["code"] for c in reason_codes(explanation, service)]

    assert codes == ["ACCOUNT_AGE", "COUNTERPARTIES", "AMOUNT_PATTERN"]
