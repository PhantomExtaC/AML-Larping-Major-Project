import asyncio
import time
import uuid

from backend.core.schemas import (
    DecisionRecord, GraphAvailability, InvestigationResult, TransactionEvent,
)
from backend.services.graph_models.explain import load_graph_explainer
from backend.services.investigation.analytics import analyse
from backend.services.investigation.escalation import should_investigate
from backend.services.investigation.graph_builder import BuildParams, build_subgraph


class InvestigationService:
    """Runs graph work in the background. It never changes a stored decision."""

    def __init__(self, store, scorer, on_result, params: BuildParams = BuildParams(),
                 max_depth: int = 100, timeout_ms: int = 5000):
        self.store, self.scorer, self.on_result, self.params = store, scorer, on_result, params
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=max_depth)
        self.timeout = timeout_ms / 1000
        self.explainer = load_graph_explainer()
        self.dropped = 0
        self.worker: asyncio.Task | None = None

    def start(self) -> None:
        self.worker = asyncio.create_task(self._run())

    async def stop(self) -> None:
        await self.queue.join()
        if self.worker:
            self.worker.cancel()

    def submit(self, event: TransactionEvent, decision: DecisionRecord,
               edge_features: dict | None = None, rule_hits: list | None = None) -> bool:
        """Returns at once, so the first result never waits for graph work."""
        if not should_investigate(decision, rule_hits):
            return False
        try:
            self.queue.put_nowait((event, edge_features))
        except asyncio.QueueFull:
            self.dropped += 1
            return False
        return True

    async def _run(self) -> None:
        while True:
            event, edge_features = await self.queue.get()
            try:
                self.on_result(await self.investigate(event, edge_features))
            except Exception:
                self.dropped += 1  # a failing callback must not stop the worker
            finally:
                self.queue.task_done()

    async def investigate(self, event: TransactionEvent, edge_features: dict | None = None) -> InvestigationResult:
        started = time.perf_counter()
        availability, score, status, error = GraphAvailability.UNAVAILABLE_COLD_START, None, "completed", None
        nodes = edges = 0
        found: dict = {"patterns": [], "fan_in": 0, "fan_out": 0, "cycles": []}
        counterparties: list = []
        graph = None
        try:
            graph = build_subgraph(self.store, event.sender_id, event.receiver_id, event.timestamp, self.params)
            nodes, edges = len(graph.nodes), len(graph.edges)
            active = {a for e in graph.edges for a in (e.src, e.dst)}
            known = sum(a in active for a in graph.center_accounts)
            if known:
                availability = (GraphAvailability.AVAILABLE if known == 2
                                else GraphAvailability.PARTIALLY_AVAILABLE)
                found = analyse(graph, event.sender_id, event.receiver_id)
                counterparties = sorted(active - set(graph.center_accounts))[:10]
                result = await asyncio.wait_for(
                    asyncio.to_thread(self.scorer.score, graph, event, {"edge_features": edge_features}),
                    self.timeout)
                score = result.score
        except asyncio.TimeoutError:
            status, error = "timeout", "graph scoring took too long"
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"

        statistics = {k: found[k] for k in ("fan_in", "fan_out")} | {"cycles": len(found["cycles"])}
        if graph is not None:
            try:
                explanation = self.explainer.explain(event, None, {"subgraph": graph, "score": score})
                statistics["explanation"] = explanation.model_dump()
            except Exception as exc:
                status, error = "failed", f"{type(exc).__name__}: {exc}"

        return InvestigationResult(
            investigation_id=str(uuid.uuid4()), transaction_id=event.transaction_id,
            graph_risk_score=score, graph_availability=availability, investigation_status=status,
            nodes_examined=nodes, edges_examined=edges, lookback_window=self.params.lookback_days,
            max_hops=self.params.max_hops,
            graph_statistics=statistics,
            suspicious_patterns=found["patterns"], relevant_counterparties=counterparties,
            model_version=self.scorer.model_version,
            processing_latency=(time.perf_counter() - started) * 1000, error=error,
        )
