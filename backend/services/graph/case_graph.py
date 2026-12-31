from collections import defaultdict
from datetime import datetime, timedelta
from types import SimpleNamespace

from backend.services.investigation.analytics import find_cycles
from backend.services.investigation.temporal_graph_store import TemporalGraphStore, clean_time

FAN = 10  # this many different counterparties counts as fan-in or fan-out


def _rapid_pass_through(edges: list, account: str) -> bool:
    """Within 24 hours of receiving money, 90 to 110% of that amount leaves (same currency)."""
    for received in (e for e in edges if e.dst == account):
        limit = (datetime.fromisoformat(received.timestamp) + timedelta(hours=24)).isoformat()
        sent = sum(e.amount_paid for e in edges
                   if e.src == account and e.currency == received.currency
                   and received.timestamp < e.timestamp <= limit)
        if received.amount_paid and 0.9 <= sent / received.amount_paid <= 1.1:
            return True
    return False


def build_case_graph(store: TemporalGraphStore, case_id: str, accounts: list, until: str,
                     hops: int = 2, max_nodes: int = 150, lookback_days: int = 1,
                     neighbor_cap: int = 50) -> dict:
    """Graph around the case accounts, using only transactions strictly before `until`."""
    until = clean_time(until)
    start = list(dict.fromkeys(accounts))
    nodes, frontier, edges, truncated = dict.fromkeys(start[:max_nodes]), start[:max_nodes], {}, len(start) > max_nodes
    for _ in range(hops):
        following = []
        for account in frontier:
            found = store.edges_before(account, until, lookback_days, neighbor_cap + 1)
            truncated |= len(found) > neighbor_cap
            for edge in found[:neighbor_cap]:
                new = [a for a in dict.fromkeys((edge.src, edge.dst)) if a not in nodes]
                if len(nodes) + len(new) > max_nodes:
                    truncated = True
                    continue
                edges[edge] = None
                for a in new:
                    nodes[a] = None
                    following.append(a)
        frontier = following

    edges = sorted(edges)
    grouped = defaultdict(list)
    for e in edges:
        grouped[(e.src, e.dst, e.currency)].append(e)

    patterns = [{"kind": "cycle", "nodes": c} for c in find_cycles(SimpleNamespace(edges=edges))]
    reasons = defaultdict(set)
    for pattern in patterns:
        for a in pattern["nodes"]:
            reasons[a].add("cycle")
    summary = {}
    for account in nodes:
        into = [e for e in edges if e.dst == account]
        out = [e for e in edges if e.src == account]
        senders, receivers = {e.src for e in into}, {e.dst for e in out}
        summary[account] = (into, out, senders, receivers)
        for kind, others in (("fan_in", senders), ("fan_out", receivers)):
            if len(others) >= FAN:
                reasons[account].add(kind)
                patterns.append({"kind": kind, "nodes": [account, *sorted(others)]})
        if _rapid_pass_through(edges, account):
            reasons[account].add("rapid_pass_through")
            patterns.append({"kind": "rapid_pass_through", "nodes": [account]})

    def stamp(t: str) -> str:
        return t + "Z"

    return {
        "case_id": case_id,
        "window": {"from": stamp((datetime.fromisoformat(until) - timedelta(days=lookback_days)).isoformat()),
                   "to": stamp(until)},
        "truncated": truncated,
        "nodes": [{
            "id": a, "bank": a.split("::")[0], "flagged": a in start,
            "in_degree": len(senders), "out_degree": len(receivers),
            # Totals add amounts as recorded, without converting currencies.
            "total_in": f"{sum(e.amount_paid for e in into):.2f}",
            "total_out": f"{sum(e.amount_paid for e in out):.2f}",
            "reasons": sorted(reasons[a]),
        } for a, (into, out, senders, receivers) in summary.items()],
        "edges": [{
            "source": s, "target": d, "currency": currency, "tx_count": len(group),
            "amount_sum": f"{sum(e.amount_paid for e in group):.2f}",
            "first_ts": stamp(group[0].timestamp), "last_ts": stamp(group[-1].timestamp),
        } for (s, d, currency), group in grouped.items()],
        "patterns": patterns,
    }
