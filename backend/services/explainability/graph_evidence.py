from typing import List

from backend.core.schemas import GraphAvailability, InvestigationResult


def graph_available(investigation: InvestigationResult | None) -> bool:
    return (
        investigation is not None
        and investigation.graph_availability != GraphAvailability.UNAVAILABLE_COLD_START
    )


def graph_sentences(investigation: InvestigationResult | None) -> List[str]:
    if investigation is None:
        return ["No graph investigation was run for this transaction."]
    if not graph_available(investigation):
        return ["Graph evidence is unavailable because the accounts have too little history."]

    sentences = [
        f"The graph investigation examined {investigation.nodes_examined} accounts "
        f"and {investigation.edges_examined} transactions."
    ]
    if investigation.graph_availability == GraphAvailability.PARTIALLY_AVAILABLE:
        sentences.append("Graph evidence is only partly available.")
    if investigation.suspicious_patterns:
        sentences.append("Patterns that may merit review: " + ", ".join(investigation.suspicious_patterns) + ".")
    return sentences
