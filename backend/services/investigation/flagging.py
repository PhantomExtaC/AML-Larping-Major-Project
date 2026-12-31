RULE_VERSION = "graph-flags-v1"


def flag_accounts(case_graph: dict, rule_hits: list | None = None) -> list:
    """rule_hits: [{"account": id, "code": str}]. Returns the flagged_accounts of report_ready."""
    reasons: dict = {}
    for node in case_graph["nodes"]:
        if node["reasons"]:
            reasons.setdefault(node["id"], set()).update(node["reasons"])
    for hit in rule_hits or []:
        reasons.setdefault(hit["account"], set()).add(hit["code"])
    return [{"account": a, "reason_codes": sorted(codes)} for a, codes in sorted(reasons.items())]


def precision_recall(flagged: list, injected: set) -> dict:
    """Compare flagged accounts with the accounts of injected scenarios. For evaluation only."""
    found = {f["account"] for f in flagged}
    correct = len(found & injected)
    return {
        "precision": correct / len(found) if found else None,
        "recall": correct / len(injected) if injected else None,
        "missed": sorted(injected - found),
    }
