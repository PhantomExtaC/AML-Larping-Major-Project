import asyncio
from datetime import UTC, datetime

import anyio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.core.config import get_settings
from backend.core.schemas import (
    SimulationStatus,
    SimulationStatusMessage,
)
from backend.services.pipeline.event_bus import SubscriptionClosed

router = APIRouter()


@router.websocket("/stream")
async def stream(websocket: WebSocket):
    origin = websocket.headers.get("origin")

    allowed_origins = set(
        get_settings().api.cors_origins
    ) | {
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    }

    if origin is not None and origin not in allowed_origins:
        await websocket.close(code=1008)
        return

    bus = websocket.app.state.event_bus
    controller = websocket.app.state.controller

    subscription = bus.subscribe()

    try:
        await websocket.accept()

        current_status = SimulationStatus.model_validate(
            controller.status().model_dump()
        )

        initial = SimulationStatusMessage(
            timestamp=datetime.now(UTC).isoformat(),
            status=current_status,
        )

        await websocket.send_json(
            initial.model_dump(mode="json")
        )

        async with anyio.create_task_group() as group:

            async def send_notifications():
                try:
                    while True:
                        message = await subscription.receive()

                        await websocket.send_json(
                            message.model_dump(mode="json")
                        )

                except (
                    WebSocketDisconnect,
                    SubscriptionClosed,
                    OSError,
                ):
                    pass

                finally:
                    group.cancel_scope.cancel()

            async def watch_disconnect():
                try:
                    while True:
                        message = await websocket.receive()

                        if (
                            message["type"]
                            == "websocket.disconnect"
                        ):
                            return

                except (WebSocketDisconnect, OSError):
                    pass

                finally:
                    group.cancel_scope.cancel()

            group.start_soon(send_notifications)
            group.start_soon(watch_disconnect)

    except (
        asyncio.CancelledError,
        WebSocketDisconnect,
        SubscriptionClosed,
        OSError,
    ):
        # Connection termination is normal.
        pass

    finally:
        # Synchronous cleanup cannot be interrupted
        # by asynchronous cancellation.
        bus.unsubscribe(subscription)
