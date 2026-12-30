from collections import defaultdict

from backend.core.schemas import Subgraph


def find_cycles(subgraph: Subgraph, max_length: int = 4) -> list:
    """Directed loops of 2 to max_length accounts. Time order is not checked."""
    out = defaultdict(set)
    for e in subgraph.edges:
        out[e.src].add(e.dst)
    cycles = []

    def walk(path):
        for nxt in sorted(out.get(path[-1], ())):
            if nxt == path[0] and len(path) > 1:
                cycles.append(list(path))
            elif nxt > path[0] and nxt not in path and len(path) < max_length:
                walk(path + [nxt])

    for start in sorted(out):
        walk([start])
    return cycles


def analyse(subgraph: Subgraph, sender: str, receiver: str, many: int = 10) -> dict:
    senders_in = {e.src for e in subgraph.edges if e.dst == receiver}
    receivers_out = {e.dst for e in subgraph.edges if e.src == sender}
    cycles = [c for c in find_cycles(subgraph) if sender in c or receiver in c]
    patterns = []
    if cycles:
        patterns.append(f"money loop among {len(cycles[0])} accounts")
    if len(senders_in) >= many:
        patterns.append("many senders into the receiver")
    if len(receivers_out) >= many:
        patterns.append("many receivers from the sender")
    return {"cycles": cycles, "fan_in": len(senders_in), "fan_out": len(receivers_out), "patterns": patterns}
