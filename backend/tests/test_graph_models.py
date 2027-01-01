import pytest

from backend.services.graph_models.base import GraphScorer
from backend.services.graph_models.registry import load_graph_scorer


def test_null_scorer_gives_no_score(tmp_path):
    config = tmp_path / "null.yaml"
    config.write_text('active_model: "null"\n', encoding="utf-8")
    scorer = load_graph_scorer(config)
    result = scorer.score(None, None)

    assert isinstance(scorer, GraphScorer)
    assert scorer.healthcheck()
    assert result.score is None
    assert result.availability.value == "graph_unavailable_cold_start"


def test_unknown_model_is_rejected(tmp_path):
    config = tmp_path / "bad.yaml"
    config.write_text("active_model: nope\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_graph_scorer(config)
