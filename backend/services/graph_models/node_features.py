from typing import Dict, List

from backend.core.schemas import Subgraph


def local_node_table(subgraph: Subgraph) -> Dict[str, Dict[str, float]]:
    """Aggregates for every account, computed only from the edges inside the subgraph."""
    seen: dict = {}
    for e in subgraph.edges:
        for account in (e.src, e.dst):
            seen.setdefault(account, {"out": 0, "in": 0, "out_sum": 0.0, "in_sum": 0.0, "to": set(), "from": set()})
        amount = e.edge_features["amount_paid"]
        seen[e.src]["out"] += 1
        seen[e.src]["out_sum"] += amount
        seen[e.src]["to"].add(e.dst)
        seen[e.dst]["in"] += 1
        seen[e.dst]["in_sum"] += amount
        seen[e.dst]["from"].add(e.src)
    return {account: _summary(v) for account, v in seen.items()}


def _summary(v: dict) -> Dict[str, float]:
    out, into, out_sum, in_sum = v["out"], v["in"], v["out_sum"], v["in_sum"]
    return {
        "train_out_tx_count": out, "train_out_amount_sum": out_sum,
        "train_out_amount_mean": out_sum / out if out else 0.0, "train_unique_receivers": len(v["to"]),
        "train_in_tx_count": into, "train_in_amount_sum": in_sum,
        "train_in_amount_mean": in_sum / into if into else 0.0, "train_unique_senders": len(v["from"]),
        "train_total_tx_count": out + into, "train_total_counterparties": len(v["to"] | v["from"]),
        "train_net_flow": in_sum - out_sum,
        "train_flow_balance": (in_sum - out_sum) / (in_sum + out_sum) if in_sum + out_sum else 0.0,
    }


def local_node_features(subgraph: Subgraph, account: str) -> Dict[str, float]:
    empty = {"out": 0, "in": 0, "out_sum": 0.0, "in_sum": 0.0, "to": set(), "from": set()}
    return local_node_table(subgraph).get(account) or _summary(empty)


def ordered(values: Dict[str, float], names: List[str]) -> List[float]:
    missing = [n for n in names if n not in values]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    return [float(values[n]) for n in names]
