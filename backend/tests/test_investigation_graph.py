from types import SimpleNamespace

from backend.services.investigation.analytics import analyse, find_cycles
from backend.services.investigation.graph_builder import BuildParams, build_subgraph
from backend.services.investigation.temporal_graph_store import TemporalGraphStore


def event(n, src, dst, hour):
    return SimpleNamespace(transaction_id=n, sender_id=src, receiver_id=dst,
                           timestamp=f"2022-09-01T{hour:02d}:00:00", amount_paid=100)


def store(*events):
    s = TemporalGraphStore()
    s.add_events(events)
    return s


def test_no_future_or_same_time_edges():
    s = store(event(1, "A", "B", 9), event(2, "A", "B", 10), event(3, "A", "B", 11))
    graph = build_subgraph(s, "A", "B", "2022-09-01T10:00:00")

    assert [e.timestamp for e in graph.edges] == ["2022-09-01T09:00:00"]


def test_caps_are_respected():
    s = store(*[event(i, "A", f"X{i}", i) for i in range(10)])
    graph = build_subgraph(s, "A", "B", "2022-09-02T00:00:00", BuildParams(max_nodes=5, max_edges=3))

    assert len(graph.nodes) <= 5 and len(graph.edges) <= 3
    assert graph.coverage_stats["truncated"]


def test_planted_three_cycle_is_found():
    s = store(event(1, "A", "B", 1), event(2, "B", "C", 2), event(3, "C", "A", 3))
    graph = build_subgraph(s, "A", "B", "2022-09-01T04:00:00")

    assert find_cycles(graph) == [["A", "B", "C"]]
    assert analyse(graph, "A", "B")["patterns"] == ["money loop among 3 accounts"]


def test_old_edges_are_evicted():
    s = TemporalGraphStore(max_age_days=1)
    s.add_events([event(1, "A", "B", 1)])
    s.add_events([SimpleNamespace(transaction_id=2, sender_id="A", receiver_id="B",
                                  timestamp="2022-09-05T00:00:00", amount_paid=1)])

    assert len(s.outgoing["A"]) == 1


def test_same_moment_in_another_format_is_excluded():
    s = store(event(1, "A", "B", 10))

    assert build_subgraph(s, "A", "B", "2022-09-01T10:00:00Z").edges == []
