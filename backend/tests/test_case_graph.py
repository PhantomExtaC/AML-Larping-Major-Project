from types import SimpleNamespace

from backend.services.graph.case_graph import build_case_graph
from backend.services.investigation.temporal_graph_store import TemporalGraphStore


def make(rows):
    store = TemporalGraphStore()
    store.add_events([
        SimpleNamespace(transaction_id=i, sender_id=s, receiver_id=d, amount_paid=v,
                        payment_currency="US Dollar", timestamp=f"2022-09-01T{i:02d}:00:00Z")
        for i, (s, d, v) in enumerate(rows)])
    return store


def kinds(graph):
    return {p["kind"] for p in graph["patterns"]}


def test_cycle_is_reported():
    store = make([("1::A", "1::B", 100), ("1::B", "1::C", 100), ("1::C", "1::A", 100)])
    graph = build_case_graph(store, "c-1", ["1::A"], "2022-09-01T23:00:00Z")

    assert "cycle" in kinds(graph) and not graph["truncated"]
    assert graph["edges"][0]["amount_sum"] == "100.00"
    assert [n["flagged"] for n in graph["nodes"] if n["id"] == "1::A"] == [True]


def test_fan_in_and_fan_out_are_reported():
    rows = [("1::HUB", f"1::R{i}", 1) for i in range(10)] + [(f"1::S{i}", "1::HUB", 1) for i in range(10)]
    graph = build_case_graph(make(rows), "c-2", ["1::HUB"], "2022-09-01T23:00:00Z")

    assert {"fan_in", "fan_out"} <= kinds(graph)


def test_node_cap_sets_the_truncation_flag():
    store = make([("1::HUB", f"1::R{i}", 1) for i in range(10)])
    graph = build_case_graph(store, "c-3", ["1::HUB"], "2022-09-01T23:00:00Z", max_nodes=4)

    assert len(graph["nodes"]) == 4 and graph["truncated"]
