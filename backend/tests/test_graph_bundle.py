import json

import pytest

torch = pytest.importorskip("torch")

from backend.core.schemas import GraphEdge, Subgraph, TransactionEvent
from backend.services.graph_models.architectures import ARCHITECTURES
from backend.services.graph_models.loader import load_graph_model
from backend.services.graph_models.node_features import local_node_features, local_node_table, ordered


def make_bundle(path, offset=0.0, architecture="graphsage_edge_v1"):
    torch.manual_seed(0)
    model = ARCHITECTURES["graphsage_edge_v1"](1, 1, 4, 3, [5, 4]).eval()
    torch.save(model.state_dict(), path / "weights.pt")
    x, edges, targets, attr = [[1.0], [2.0]], [[0], [1]], [[0], [1]], [[0.5]]
    with torch.no_grad():
        out = torch.sigmoid(model(torch.tensor(x), torch.tensor(edges), torch.tensor(targets), torch.tensor(attr)))
    (path / "parity_fixture.json").write_text(json.dumps(
        {"x": x, "edge_index": edges, "targets": targets, "target_attr": attr,
         "expected": [v + offset for v in out.tolist()]}))
    scaling = {"mean": [0.0], "scale": [1.0]}
    (path / "manifest.json").write_text(json.dumps({
        "model_name": "t", "version": "1", "architecture": architecture,
        "framework_versions": {"torch": torch.__version__}, "hidden_dim": 4, "embedding_dim": 3,
        "classifier_dims": [5, 4], "node_feature_names": ["train_out_tx_count"], "edge_feature_names": ["a"],
        "log_node_features": [], "node_scaling": scaling, "edge_scaling": scaling,
        "node_feature_mode": "subgraph_local", "training": {}, "reported_metrics": {}}))


def subgraph(when):
    edge = GraphEdge(src="A", dst="B", timestamp=when, edge_features={"amount_paid": 5.0})
    return Subgraph(nodes=[], edges=[edge], center_accounts=["A"], as_of_timestamp=when,
                    build_params={}, coverage_stats={})


EVENT = TransactionEvent.model_construct(sender_id="A", receiver_id="B", timestamp="2022-09-02T00:00:00")


def test_bundle_scores_and_ignores_future_edges(tmp_path):
    make_bundle(tmp_path)
    scorer = load_graph_model(tmp_path)
    context = {"edge_features": {"a": 1.0}}

    assert 0 <= scorer.score(subgraph("2022-09-01T00:00:00"), EVENT, context).score <= 1
    assert scorer.score(subgraph("2022-09-02T00:00:00"), EVENT, context).score is None


@pytest.mark.parametrize("change", [{"offset": 0.5}, {"architecture": "nope"}])
def test_bad_bundles_are_rejected(tmp_path, change):
    make_bundle(tmp_path, **change)

    with pytest.raises(ValueError):
        load_graph_model(tmp_path)


def test_missing_features_are_named():
    with pytest.raises(ValueError, match="b"):
        ordered({"a": 1.0}, ["a", "b"])


def test_node_table_matches_the_single_account_function():
    graph = subgraph("2022-09-01T00:00:00")

    assert local_node_table(graph)["A"] == local_node_features(graph, "A")
    assert local_node_table(graph)["B"]["train_in_amount_sum"] == 5.0
