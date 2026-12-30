from typing import Any

from backend.core.schemas import FeatureRow, ShapExplanation, Subgraph, TransactionEvent
from backend.services.investigation.analytics import analyse

DISCLAIMER = ("Graph evidence shows patterns found in earlier synthetic transactions. "
              "It is not proof of wrongdoing and does not show how much each edge changed the score.")
MAX_EDGES = 20


def pass_through(graph: Subgraph, account: str) -> bool:
    """True when the money sent out is within 10% of the money received."""
    came_in = sum(e.edge_features["amount_paid"] for e in graph.edges if e.dst == account)
    went_out = sum(e.edge_features["amount_paid"] for e in graph.edges if e.src == account)
    return came_in > 0 and 0.9 <= went_out / came_in <= 1.1


class GraphEvidenceExplainer:
    """context: {"subgraph": Subgraph, "score": float or None}. feature_row is not used."""

    def explain(self, event: TransactionEvent, feature_row: FeatureRow | None = None,
                context: Any = None) -> ShapExplanation:
        graph, score = context["subgraph"], context.get("score")
        found = analyse(graph, event.sender_id, event.receiver_id)
        patterns = list(found["patterns"])
        for account in graph.center_accounts:
            if pass_through(graph, account):
                patterns.append(f"money passing through {account}")

        loop = {(a, c[(i + 1) % len(c)]) for c in found["cycles"] for i, a in enumerate(c)}
        # Loop edges first, then the largest amounts.
        ranked = sorted(graph.edges, key=lambda e: ((e.src, e.dst) not in loop, -e.edge_features["amount_paid"]))
        return ShapExplanation(
            family="graph_evidence", base_value=0.0, margin=0.0 if score is None else score,
            top_positive=[], top_negative=[], grouped_categorical={},
            metadata={
                "score": score,
                "patterns": patterns,
                "accounts": [n.account_id for n in graph.nodes],
                "edges": [{"src": e.src, "dst": e.dst, "timestamp": e.timestamp,
                           "amount_paid": e.edge_features["amount_paid"], "in_loop": (e.src, e.dst) in loop}
                          for e in ranked[:MAX_EDGES]],
                "edges_total": len(graph.edges),
                "disclaimer": DISCLAIMER,
            },
        )
