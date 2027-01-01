from dataclasses import asdict, dataclass

from backend.core.schemas import GraphEdge, GraphNode, Subgraph
from backend.services.investigation.temporal_graph_store import TemporalGraphStore


@dataclass(frozen=True)
class BuildParams:
    max_hops: int = 2
    lookback_days: int = 30
    max_nodes: int = 150
    max_edges: int = 500
    neighbor_cap: int = 20


def build_subgraph(store: TemporalGraphStore, sender: str, receiver: str, t: str,
                   params: BuildParams = BuildParams()) -> Subgraph:
    """Breadth-first expansion using only edges before t, so the candidate is never included."""
    nodes = list(dict.fromkeys([sender, receiver]))
    seen, edges, frontier, truncated = set(nodes), {}, list(nodes), False
    for _ in range(params.max_hops):
        following = []
        for account in frontier:
            found = store.edges_before(account, t, params.lookback_days, params.neighbor_cap + 1)
            truncated |= len(found) > params.neighbor_cap
            for edge in found[: params.neighbor_cap]:
                new = [a for a in (edge.src, edge.dst) if a not in seen]
                if edge not in edges and (len(edges) >= params.max_edges or len(seen) + len(new) > params.max_nodes):
                    truncated = True
                    continue
                edges[edge] = None
                for a in new:
                    seen.add(a)
                    nodes.append(a)
                    following.append(a)
        frontier = following
    return Subgraph(
        nodes=[GraphNode(account_id=a, node_features={}) for a in nodes],
        edges=[GraphEdge(src=e.src, dst=e.dst, timestamp=e.timestamp,
                         edge_features={"amount_paid": e.amount_paid}) for e in sorted(edges)],
        center_accounts=[sender, receiver],
        as_of_timestamp=t,
        build_params=asdict(params),
        coverage_stats={"truncated": truncated, "nodes": len(nodes), "edges": len(edges)},
    )
