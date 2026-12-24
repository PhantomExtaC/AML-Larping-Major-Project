from datetime import datetime, timezone
from typing import List

from backend.core.schemas import (
    DecisionRecord, InvestigationReport, InvestigationResult, ShapExplanation, TransactionEvent,
)
from backend.services.explainability.graph_evidence import graph_available, graph_sentences


def build_report(
    event: TransactionEvent,
    decision: DecisionRecord,
    explanation: ShapExplanation,
    investigation: InvestigationResult | None = None,
    rule_hits: List[str] | None = None,
) -> InvestigationReport:
    available = graph_available(investigation)
    graph_score = investigation.graph_risk_score if available else None

    narrative = [
        f"The tabular model scored this transaction {decision.risk_score:.3f} "
        f"({decision.risk_band} band; decision: {decision.decision})."
    ]
    if explanation.top_positive:
        names = ", ".join(c.feature_name for c in explanation.top_positive[:3])
        narrative.append(f"The factors that raised the model score most were: {names}.")
    narrative += graph_sentences(investigation)
    if graph_score is not None:
        narrative.append(f"The graph model scored it {graph_score:.3f}. The two scores are not combined.")

    limitations = [
        "The data is synthetic.",
        "Model scores are uncalibrated and are not probabilities of wrongdoing.",
        "Explanations show model behaviour, not cause or proof.",
    ]
    if not available:
        limitations.append("This report has no graph evidence.")
    if decision.investigation_deferred:
        limitations.append("Investigation was deferred because of the budget.")

    versions = {
        "model": decision.model_version,
        "features": decision.feature_version,
        "thresholds": decision.threshold_version,
    }
    if investigation is not None:
        versions["graph_model"] = investigation.model_version

    return InvestigationReport(
        # Simulation metadata is removed so ground truth cannot leak into a report.
        transaction=event.model_copy(update={"sim_metadata": None}),
        decision=decision,
        investigation=investigation,
        explanation=explanation,
        xgboost_score=decision.risk_score,
        graph_score=graph_score,
        rule_hits=rule_hits or [],
        narrative=" ".join(narrative),
        limitations=limitations,
        versions=versions,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
