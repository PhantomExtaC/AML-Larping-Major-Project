import pytest

from backend.services.inference.base import TabularScorer
from backend.services.inference.registry import load_tabular_scorer


def test_default_scorer_follows_protocol():
    scorer = load_tabular_scorer()

    assert isinstance(scorer, TabularScorer)
    assert scorer.model_info()["family"] == "xgboost"
    assert scorer.model_info()["feature_version"] == "f4_v1"
    assert scorer.model_version.startswith("xgboost_f4_v1-")


def test_unknown_family_is_rejected(tmp_path):
    config = tmp_path / "bad.yaml"
    config.write_text("family: nope\nactive_model: x\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_tabular_scorer(config)
