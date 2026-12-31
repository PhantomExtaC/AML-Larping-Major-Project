from types import SimpleNamespace

from backend.services.investigation.graph_features import graph_features
from backend.services.investigation.temporal_graph_store import TemporalGraphStore


def event(n, src, dst):
    return SimpleNamespace(transaction_id=n, sender_id=src, receiver_id=dst, amount_paid=100,
                           timestamp=f"2022-09-01T0{n}:00:00")


def test_event_by_event_matches_loading_everything():
    events = [event(1, "A", "B"), event(2, "B", "C"), event(3, "C", "A"), event(4, "A", "B")]
    full, live = TemporalGraphStore(), TemporalGraphStore()
    full.add_events(events)

    for e in events:
        args = (e.sender_id, e.receiver_id, e.timestamp)
        assert graph_features(live, *args) == graph_features(full, *args)
        live.add_events([e])

    assert graph_features(full, "A", "B", "2022-09-01T04:00:00") == [1.0, 1.0, 3.0]
