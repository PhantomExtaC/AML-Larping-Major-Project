from backend.services.investigation.analytics import find_cycles
from backend.services.investigation.graph_builder import build_subgraph

GRAPH_FEATURE_VERSION = "f4_v1_plus_graph_h1"
GRAPH_FEATURES = ["graph_cycle_count", "graph_flow_through", "graph_component_size"]


def graph_features(store, sender: str, receiver: str, t: str) -> list:
    """Uses only edges before t. The same function serves training and live use."""
    graph = build_subgraph(store, sender, receiver, t)
    cycles = sum(sender in c or receiver in c for c in find_cycles(graph))
    came_in = sum(e.edge_features["amount_paid"] for e in graph.edges if e.dst == sender)
    went_out = sum(e.edge_features["amount_paid"] for e in graph.edges if e.src == sender)
    flow = min(came_in, went_out) / max(came_in, went_out) if came_in and went_out else 0.0
    return [float(cycles), float(flow), float(len(graph.nodes))]
