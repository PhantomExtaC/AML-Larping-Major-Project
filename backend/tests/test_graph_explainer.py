from types import SimpleNamespace

from backend.services.graph_models.explain import load_graph_explainer
from backend.services.investigation.graph_builder import build_subgraph
from backend.services.investigation.temporal_graph_store import TemporalGraphStore


def test_evidence_lists_the_loop_edges_first():
    store = TemporalGraphStore()
    rows = [("A", "B", 100), ("B", "C", 100), ("C", "A", 100), ("D", "A", 900)]
    store.add_events([
        SimpleNamespace(transaction_id=i, sender_id=s, receiver_id=d, amount_paid=v,
                        timestamp=f"2022-09-01T0{i}:00:00")
        for i, (s, d, v) in enumerate(rows)])
    event = SimpleNamespace(sender_id="A", receiver_id="B", timestamp="2022-09-02T00:00:00")
    graph = build_subgraph(store, "A", "B", event.timestamp)

    result = load_graph_explainer().explain(event, context={"subgraph": graph, "score": None})

    assert result.family == "graph_evidence"
    assert "money loop among 3 accounts" in result.metadata["patterns"]
    assert [e["in_loop"] for e in result.metadata["edges"]] == [True, True, True, False]
