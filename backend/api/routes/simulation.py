from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.api.lifecycle import (
    ReplayAlreadyStarted,
    ReplayController,
)
from backend.api.response_models import (
    ModelStatus,
    ReplayMetrics,
    ReplayRequest,
    ReplayStatus,
)

router = APIRouter()


def get_controller(request: Request) -> ReplayController:
    return request.app.state.controller


Controller = Annotated[
    ReplayController,
    Depends(get_controller),
]


@router.post(
    "/simulation/start",
    response_model=ReplayStatus,
    status_code=202,
    tags=["Simulation"],
)
async def start_simulation(
    request: ReplayRequest,
    controller: Controller,
) -> ReplayStatus:
    try:
        return controller.start(request)

    except ReplayAlreadyStarted as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc


@router.get(
    "/simulation/status",
    response_model=ReplayStatus,
    tags=["Simulation"],
)
async def simulation_status(
    controller: Controller,
) -> ReplayStatus:
    return controller.status()


@router.get(
    "/models",
    response_model=ModelStatus,
    tags=["Models"],
)
async def model_status(
    controller: Controller,
) -> ModelStatus:
    return controller.models


@router.get(
    "/metrics",
    response_model=ReplayMetrics,
    tags=["Metrics"],
)
async def metrics(
    controller: Controller,
) -> ReplayMetrics:
    return controller.metrics()
