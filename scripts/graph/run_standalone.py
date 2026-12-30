"""Score a file of events with the graph module alone. Events must be in time order."""
import json
import sys
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

from backend.services.graph_models.registry import load_graph_scorer
from backend.services.investigation.analytics import analyse
from backend.services.investigation.graph_builder import build_subgraph
from backend.services.investigation.temporal_graph_store import TemporalGraphStore

path = Path(sys.argv[1] if len(sys.argv) > 1 else "scripts/graph/fixture_events.jsonl")
events = [SimpleNamespace(**json.loads(line)) for line in path.read_text("utf-8").splitlines() if line]
store, scorer = TemporalGraphStore(), load_graph_scorer()

# Events with the same time are all scored before any of them is added.
for _, group in groupby(events, key=lambda e: e.timestamp):
    batch = list(group)
    for event in batch:
        graph = build_subgraph(store, event.sender_id, event.receiver_id, event.timestamp)
        context = {"edge_features": getattr(event, "edge_features", None)}
        if context["edge_features"] is None and hasattr(scorer, "manifest"):
            # The fixture has no engineered features, so zeros are used. Scores are not meaningful.
            context["edge_features"] = {n: 0.0 for n in scorer.manifest.edge_feature_names}
        result = scorer.score(graph, event, context)
        found = analyse(graph, event.sender_id, event.receiver_id)
        print(event.transaction_id, result.availability.value, result.score, found["patterns"])
    store.add_events(batch)
