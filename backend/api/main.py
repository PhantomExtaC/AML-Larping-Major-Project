import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.lifecycle import ReplayController
from backend.api.replay import ReplayPlan, prepare_replay
from backend.api.response_models import ReplayRequest
from backend.api.routes import records, simulation, stream
from backend.core.config import get_settings
from backend.core.logging import setup_logging
from backend.services.pipeline.event_bus import EventBus
from backend.services.storage.sqlite_storage import SQLiteStorage

logger = logging.getLogger("aml")
settings = get_settings()

ROOT = Path(__file__).resolve().parents[2]


def create_app(
    storage: SQLiteStorage | None = None,
    prepare: Callable[
        [ReplayRequest], ReplayPlan
    ] = prepare_replay,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        setup_logging()

        logger.info(
            "Starting AML Simulation Platform backend"
        )

        if storage is not None:
            application.state.storage = storage
        else:
            database = (
                ROOT
                / "results"
                / "reports"
                / "local_check"
                / "a5"
                / "api.sqlite"
            )

            database.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            application.state.storage = SQLiteStorage(
                database,
                run_id=uuid4().hex,
            )

        application.state.event_bus = EventBus()

        application.state.controller = ReplayController(
            storage=application.state.storage,
            event_bus=application.state.event_bus,
            prepare=prepare,
        )

        try:
            yield
        finally:
            await application.state.controller.shutdown()

            logger.info(
                "Shutting down AML Simulation Platform backend"
            )

    application = FastAPI(
        title="AML Simulation Platform",
        description=(
            "Explainable, Multi-Agent AML Simulation "
            "and Risk Investigation API"
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health")
    async def health_check():
        return {
            "status": "ok",
            "service": "aml-playground",
        }

    application.include_router(
        records.router,
        prefix="/api/v1",
    )

    application.include_router(
        simulation.router,
        prefix="/api/v1",
    )

    application.include_router(stream.router)

    return application


app = create_app()
