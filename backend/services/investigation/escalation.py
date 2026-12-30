from backend.core.schemas import DecisionRecord


def should_investigate(decision: DecisionRecord, rule_hits: list | None = None) -> bool:
    """The risk policy sets the score escalation and budget. A rule hit can also escalate."""
    if decision.investigation_deferred:
        return False
    return decision.escalation_required or bool(rule_hits)
