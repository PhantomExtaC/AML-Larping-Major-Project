from typing import Dict, List

from backend.core.schemas import Subgraph


def local_node_features(subgraph: Subgraph, account: str) -> Dict[str, float]:
    """Aggregates computed only from the edges inside the subgraph."""
    out = [e for e in subgraph.edges if e.src == account]
    into = [e for e in subgraph.edges if e.dst == account]
    out_sum = sum(e.edge_features["amount_paid"] for e in out)
    in_sum = sum(e.edge_features["amount_paid"] for e in into)
    receivers, senders = {e.dst for e in out}, {e.src for e in into}
    return {
        "train_out_tx_count": len(out), "train_out_amount_sum": out_sum,
        "train_out_amount_mean": out_sum / len(out) if out else 0.0, "train_unique_receivers": len(receivers),
        "train_in_tx_count": len(into), "train_in_amount_sum": in_sum,
        "train_in_amount_mean": in_sum / len(into) if into else 0.0, "train_unique_senders": len(senders),
        "train_total_tx_count": len(out) + len(into),
        "train_total_counterparties": len(receivers | senders),
        "train_net_flow": in_sum - out_sum,
        "train_flow_balance": (in_sum - out_sum) / (in_sum + out_sum) if in_sum + out_sum else 0.0,
    }


def ordered(values: Dict[str, float], names: List[str]) -> List[float]:
    missing = [n for n in names if n not in values]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    return [float(values[n]) for n in names]
