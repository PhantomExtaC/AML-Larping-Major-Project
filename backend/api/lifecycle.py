import asyncio
import logging
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict
from datetime import UTC, datetime

from backend.api.replay import ReplayPlan, prepare_replay
from backend.api.response_models import (
    ModelStatus,
    ReplayMetrics,
    ReplayRequest,
    ReplayStatus,
    TabularModelView,
)
from backend.core.schemas import (
    ErrorMessage,
    SimulationStatus,
    SimulationStatusMessage,
)
from backend.services.pipeline.event_bus import EventBus
from backend.services.pipeline.orchestrator import (
    PipelineOrchestrator,
    PipelineStats,
)
from backend.services.storage.sqlite_storage import SQLiteStorage

logger = logging.getLogger("aml")


class ReplayAlreadyStarted(RuntimeError):
    """A new application run is required."""


class ReplayController:
    def __init__(
        self,
        storage: SQLiteStorage,
        event_bus: EventBus,
        prepare: Callable[
            [ReplayRequest], ReplayPlan
        ] = prepare_replay,
    ):
        self.storage = storage
        self.event_bus = event_bus
        self.prepare = prepare

        self.phase = "idle"
        self.request: ReplayRequest | None = None
        self.pipeline: PipelineOrchestrator | None = None
        self.task: asyncio.Task | None = None
        self.error: str | None = None
        self.models = ModelStatus()

    @property
    def stats(self) -> PipelineStats:
        if self.pipeline is None:
            return PipelineStats()

        return self.pipeline.stats

    def status(self) -> ReplayStatus:
        latest = self.storage.list_scored_transactions(
            limit=1
        )

        current_time = (
            latest[0][0].timestamp if latest else ""
        )

        return ReplayStatus(
            run_id=self.storage.run_id,
            phase=self.phase,
            source=(
                self.request.source
                if self.request is not None
                else None
            ),
            active=self.phase in ("preparing", "running"),
            processed_count=self.stats.scored,
            alerts_generated=self.stats.alerts,
            current_time=current_time,
            error=self.error,
        )

    def metrics(self) -> ReplayMetrics:
        return ReplayMetrics(
            **asdict(self.stats),
            persisted_decisions=self.storage.count_decisions(),
            persisted_alerts=self.storage.count_alerts(),
            published_messages=self.event_bus.published_messages,
            dropped_notifications=self.event_bus.dropped_messages,
            subscribers=self.event_bus.subscriber_count,
        )

    def publish_status(self) -> None:
        status = SimulationStatus.model_validate(
            self.status().model_dump()
        )

        self.event_bus.publish(
            SimulationStatusMessage(
                timestamp=datetime.now(UTC).isoformat(),
                status=status,
            )
        )

    def start(self, request: ReplayRequest) -> ReplayStatus:
        if (
            self.phase != "idle"
            or self.storage.count_decisions() > 0
        ):
            raise ReplayAlreadyStarted(
                "Restart the application for a new replay."
            )

        self.request = request
        self.phase = "preparing"
        self.publish_status()

        self.task = asyncio.create_task(
            self._run(request)
        )

        return self.status()

    async def _run(self, request: ReplayRequest) -> None:
        try:
            plan = await asyncio.to_thread(
                self.prepare,
                request,
            )

            self.models = ModelStatus(
                loaded=True,
                tabular=TabularModelView.model_validate(
                    plan.runtime.scorer.model_info()
                ),
                threshold_source=plan.runtime.threshold_source,
                graph_scorer=type(plan.graph_scorer).__name__,
            )

            self.pipeline = PipelineOrchestrator(
                runtime=plan.runtime,
                storage=self.storage,
                event_bus=self.event_bus,
                graph_scorer=plan.graph_scorer,
                feature_engine=plan.feature_engine,
            )

            self.phase = "running"
            self.publish_status()

            await self.pipeline.run(
                plan.events,
                warmup_ids=plan.warmup_ids,
            )

            self.phase = "completed"

        except asyncio.CancelledError:
            self.phase = "cancelled"
            raise

        except Exception:
            logger.exception("Replay failed")

            self.phase = "failed"
            self.error = "Replay failed. See backend logs."

            self.event_bus.publish(
                ErrorMessage(
                    timestamp=datetime.now(UTC).isoformat(),
                    error_code="REPLAY_FAILED",
                    details=self.error,
                )
            )

        finally:
            self.publish_status()

    async def shutdown(self) -> None:
        if self.task is not None and not self.task.done():
            self.task.cancel()

            with suppress(asyncio.CancelledError):
                await self.task
