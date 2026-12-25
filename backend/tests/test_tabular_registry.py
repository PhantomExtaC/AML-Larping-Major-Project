import lightgbm as lgb
import numpy as np
from backend.services.features.feature_contract import FeatureContract
from backend.services.inference.lightgbm_scorer import LightGBMScorer
import lightgbm as lgb
import numpy as np
from backend.services.features.feature_contract import FeatureContract
from backend.services.inference.lightgbm_scorer import LightGBMScorer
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


def test_lightgbm_scorer_explains_itself(tmp_path):
    contract = FeatureContract()
    rng = np.random.default_rng(0)
    x = rng.random((200, len(contract.feature_names)))
    names = contract.feature_names
    data = lgb.Dataset(x, label=(x[:, 0] > 0.5), feature_name=names)
    lgb.train({"objective": "binary", "verbosity": -1}, data, 3).save_model(str(tmp_path / "model.txt"))
    scorer = LightGBMScorer(tmp_path / "model.txt", contract)

    contribs = scorer.predict_contribs(x[:5])

    assert np.allclose(contribs.sum(axis=1), scorer.booster.predict(x[:5], raw_score=True))


def test_lightgbm_scorer_explains_itself(tmp_path):
    contract = FeatureContract()
    rng = np.random.default_rng(0)
    x = rng.random((200, len(contract.feature_names)))
    names = contract.feature_names
    data = lgb.Dataset(x, label=(x[:, 0] > 0.5), feature_name=names)
    lgb.train({"objective": "binary", "verbosity": -1}, data, 3).save_model(str(tmp_path / "model.txt"))
    scorer = LightGBMScorer(tmp_path / "model.txt", contract)

    contribs = scorer.predict_contribs(x[:5])

    assert np.allclose(contribs.sum(axis=1), scorer.booster.predict(x[:5], raw_score=True))
