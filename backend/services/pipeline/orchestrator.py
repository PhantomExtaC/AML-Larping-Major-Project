import asyncio
import json
import math
import time
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass

from backend.core.schemas import (
    AlertCreatedMessage,
    DecisionRecord,
    ErrorMessage,
    InvestigationResult,
    InvestigationUpdatedMessage,
    TransactionEvent,
    TransactionScoredMessage,
)
from backend.services.features.online_feature_engine import OnlineFeatureEngine
from backend.services.graph_models.base import GraphScorer
from backend.services.inference.registry import TabularRuntime
from backend.services.investigation.investigation_service import InvestigationService
from backend.services.investigation.temporal_graph_store import TemporalGraphStore
from backend.services.pipeline.event_bus import EventBus
from backend.services.rules.config import load_rules_config
from backend.services.rules.engine import RuleEngine
from backend.services.storage.sqlite_storage import SQLiteStorage


@dataclass
class PipelineStats:
    received: int = 0
    warmup: int = 0
    scored: int = 0
    alerts: int = 0
    escalated: int = 0
    deferred: int = 0
    investigations_completed: int = 0
    investigations_failed: int = 0


def timestamp_batches(
    events: Iterable[TransactionEvent],
) -> Iterator[list[TransactionEvent]]:
    """Group consecutive events sharing the same timestamp."""

    batch = []

    for event in events:
        if batch:
            previous = batch[0].timestamp

            if event.timestamp < previous:
                raise ValueError("Transaction stream is out of order.")

            if event.timestamp != previous:
                yield batch
                batch = []

        batch.append(event)

    if batch:
        yield batch


class PipelineOrchestrator:
    """Connect event processing, persistent decisions and investigation."""

    def __init__(
        self,
        runtime: TabularRuntime,
        storage: SQLiteStorage,
        event_bus: EventBus,
        graph_scorer: GraphScorer,
        feature_engine: OnlineFeatureEngine | None = None,
        graph_store: TemporalGraphStore | None = None,
        rule_engine: RuleEngine | None = None,
    ):
        self.runtime = runtime
        self.storage = storage
        self.event_bus = event_bus

        self.feature_engine = (
            feature_engine
            if feature_engine is not None
            else OnlineFeatureEngine()
        )

        self.graph_store = (
            graph_store
            if graph_store is not None
            else TemporalGraphStore()
        )

        self.rule_engine = rule_engine

        if self.rule_engine is None:
            rules_config = load_rules_config()

            if rules_config.graph_escalation_enabled:
                self.rule_engine = RuleEngine(rules_config)

        self.stats = PipelineStats()

        self._used = False
        self._seen_ids: set[int] = set()
        self._graph_failed = False

        self._loop = None
        self._callback_errors: list[Exception] = []

        self.investigation_service = InvestigationService(
            self.graph_store,
            graph_scorer,
            self._on_investigation_result,
        )

    def _on_investigation_result(
        self,
        result: InvestigationResult,
    ) -> None:
        """Return investigation results to the event-loop thread."""

        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        if current_loop is self._loop:
            self._persist_investigation(result)

        else:
            self._loop.call_soon_threadsafe(
                self._persist_investigation,
                result,
            )

    def _persist_investigation(
        self,
        result: InvestigationResult,
    ) -> None:
        try:
            failed = (
                result.investigation_status == "failed"
                or result.error is not None
            )

            if failed:
                self.storage.save_investigation(
                    transaction_id=result.transaction_id,
                    status="failed",
                    error_message=(
                        result.error or "Investigation failed."
                    ),
                )

                self.stats.investigations_failed += 1

            else:
                self.storage.save_investigation(
                    transaction_id=result.transaction_id,
                    status="completed",
                    result=json.loads(result.model_dump_json()),
                )

                self.stats.investigations_completed += 1

            decision = self.storage.get_decision(
                result.transaction_id
            )

            if decision is None:
                raise RuntimeError("Missing initial decision.")

            self.event_bus.publish(
                InvestigationUpdatedMessage(
                    timestamp=decision.scoring_timestamp,
                    investigation_id=result.investigation_id,
                    status=result.investigation_status,
                )
            )

        except Exception as exc:
            self._callback_errors.append(exc)

    def _record_graph_failure(
        self,
        decision: DecisionRecord,
        reason: str,
    ) -> None:
        self.storage.save_investigation(
            transaction_id=decision.transaction_id,
            status="failed",
            error_message=reason,
        )

        self.stats.investigations_failed += 1

        self.event_bus.publish(
            ErrorMessage(
                timestamp=decision.scoring_timestamp,
                error_code="INVESTIGATION_FAILED",
                details=(
                    f"Investigation failed for transaction "
                    f"{decision.transaction_id}."
                ),
            )
        )

    def _process_batch(
        self,
        batch: list[TransactionEvent],
        warmup_ids: Collection[int],
    ) -> None:
        transaction_ids = [
            event.transaction_id for event in batch
        ]

        if len(set(transaction_ids)) != len(transaction_ids):
            raise ValueError("Duplicate transaction ID in batch.")

        if self._seen_ids.intersection(transaction_ids):
            raise ValueError("Duplicate transaction ID in stream.")

        start = time.perf_counter()

        # Extract all features from the same pre-batch state.
        # The existing feature engine then updates its state.
        features = self.feature_engine.process_batch(batch)

        if [
            row.transaction_id for row in features
        ] != transaction_ids:
            raise RuntimeError("Feature row alignment failed.")

        rule_hits = (
            self.rule_engine.process_batch(
                batch,
                features,
                warmup_ids,
            )
            if self.rule_engine is not None
            else {}
        )

        active = [
            (event, row)
            for event, row in zip(batch, features)
            if event.transaction_id not in warmup_ids
        ]

        results = []

        queue = self.investigation_service.queue
        available_slots = max(
            0, queue.maxsize - queue.qsize()
        )

        if active:
            scores = self.runtime.scorer.score_rows(
                [row for _, row in active]
            )

            if len(scores) != len(active):
                raise RuntimeError("Model score alignment failed.")

            latency_ms = (
                (time.perf_counter() - start)
                * 1000.0 / len(active)
            )

            for (event, row), raw_score in zip(active, scores):
                score = float(raw_score)

                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Invalid model risk score.")

                decision = self.runtime.policy.process_decision(
                    transaction_id=row.transaction_id,
                    risk_score=score,
                    model_version=self.runtime.scorer.model_version,
                    feature_version=self.runtime.scorer.feature_version,
                    latency_ms=latency_ms,
                    graph_rule_triggered=(
                        self.rule_engine.graph_triggered(
                            rule_hits.get(event.transaction_id, [])
                        )
                        if self.rule_engine is not None
                        else False
                    ),
                    investigation_capacity_available=(
                        available_slots > 0
                    ),
                )

                if (
                    decision.escalation_required
                    and not decision.investigation_deferred
                ):
                    available_slots -= 1

                results.append((event, decision))

            # Persist the complete scored batch before publication.
            self.storage.save_first_results(results)

            for event, decision in results:
                self.event_bus.publish(
                    TransactionScoredMessage(
                        timestamp=decision.scoring_timestamp,
                        transaction_id=event.transaction_id,
                        risk_score=decision.risk_score,
                        decision=decision.decision,
                    )
                )

                if decision.decision == "alert":
                    self.event_bus.publish(
                        AlertCreatedMessage(
                            timestamp=decision.scoring_timestamp,
                            transaction_id=event.transaction_id,
                            risk_band=decision.risk_band,
                        )
                    )

                    self.stats.alerts += 1

                if decision.escalation_required:
                    self.stats.escalated += 1

                if decision.investigation_deferred:
                    self.stats.deferred += 1

        self._seen_ids.update(transaction_ids)

        self.stats.received += len(batch)
        self.stats.scored += len(results)
        self.stats.warmup += len(batch) - len(active)

        # Graph processing begins only after initial decisions
        # have been persisted and all scoring messages published.
        if not self._graph_failed:
            try:
                self.graph_store.add_events(batch)

            except Exception:
                self._graph_failed = True

        for event, decision in results:
            if not decision.escalation_required:
                continue

            if decision.investigation_deferred:
                continue

            if self._graph_failed:
                self._record_graph_failure(
                    decision,
                    "Graph store update failed.",
                )
                continue

            try:
                accepted = self.investigation_service.submit(
                    event,
                    decision.model_copy(deep=True),
                )

            except Exception as exc:
                self._record_graph_failure(
                    decision,
                    str(exc),
                )
                continue

            if not accepted:
                self._record_graph_failure(
                    decision,
                    "Investigation queue rejected the request.",
                )

    async def run(
        self,
        source: Iterable[TransactionEvent],
        warmup_ids: Collection[int] = (),
    ) -> PipelineStats:
        """Process a new run in chronological order."""

        if self._used:
            raise RuntimeError(
                "Create a new orchestrator for each run."
            )

        if self.storage.count_decisions() != 0:
            raise RuntimeError(
                "Existing run recovery is not implemented."
            )

        self._used = True
        self._loop = asyncio.get_running_loop()

        self.investigation_service.start()

        try:
            for batch in timestamp_batches(source):
                self._process_batch(batch, warmup_ids)

                # Give investigation workers an opportunity to run.
                await asyncio.sleep(0)

        finally:
            await self.investigation_service.stop()

            await asyncio.sleep(0)

        if self._callback_errors:
            raise RuntimeError(
                "Investigation result persistence failed."
            ) from self._callback_errors[0]

        return self.stats
