import logging
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import records
from backend.core.config import get_settings
from backend.core.logging import setup_logging
from backend.services.storage.sqlite_storage import SQLiteStorage

logger = logging.getLogger("aml")
settings = get_settings()

ROOT = Path(__file__).resolve().parents[2]


def create_app(
    storage: SQLiteStorage | None = None,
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

        yield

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

    return application


app = create_app()
