from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from backend.api.response_models import (
    InvestigationResponse,
    InvestigationView,
    ScoredTransaction,
    TransactionPage,
    TransactionView,
)
from backend.core.schemas import DecisionRecord, TransactionEvent
from backend.services.storage.sqlite_storage import SQLiteStorage

router = APIRouter()


def get_storage(request: Request) -> SQLiteStorage:
    return request.app.state.storage


Storage = Annotated[SQLiteStorage, Depends(get_storage)]
PageLimit = Annotated[int, Query(ge=1, le=1000)]
PageOffset = Annotated[int, Query(ge=0)]


def to_response(
    event: TransactionEvent,
    decision: DecisionRecord,
) -> ScoredTransaction:
    return ScoredTransaction(
        transaction=TransactionView.model_validate(
            event.model_dump(exclude={"sim_metadata"})
        ),
        decision=decision,
    )


@router.get(
    "/transactions",
    response_model=TransactionPage,
    tags=["Transactions"],
)
def list_transactions(
    storage: Storage,
    limit: PageLimit = 100,
    offset: PageOffset = 0,
) -> TransactionPage:
    records = storage.list_scored_transactions(
        limit=limit,
        offset=offset,
    )

    return TransactionPage(
        items=[
            to_response(event, decision)
            for event, decision in records
        ],
        limit=limit,
        offset=offset,
    )


@router.get(
    "/transactions/{transaction_id}",
    response_model=ScoredTransaction,
    tags=["Transactions"],
)
def get_transaction(
    transaction_id: int,
    storage: Storage,
) -> ScoredTransaction:
    record = storage.get_scored_transaction(
        transaction_id
    )

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Transaction not found.",
        )

    return to_response(*record)


@router.get(
    "/alerts",
    response_model=TransactionPage,
    tags=["Alerts"],
)
def list_alerts(
    storage: Storage,
    limit: PageLimit = 100,
    offset: PageOffset = 0,
) -> TransactionPage:
    records = storage.list_scored_transactions(
        limit=limit,
        offset=offset,
        alerts_only=True,
    )

    return TransactionPage(
        items=[
            to_response(event, decision)
            for event, decision in records
        ],
        limit=limit,
        offset=offset,
    )


@router.get(
    "/investigations/{transaction_id}",
    response_model=InvestigationResponse,
    tags=["Investigations"],
)
def get_investigation(
    transaction_id: int,
    storage: Storage,
    attempt: Annotated[int, Query(ge=1)] = 1,
) -> InvestigationResponse:
    record = storage.get_investigation(
        transaction_id,
        attempt=attempt,
    )

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Investigation result not found.",
        )

    result = None

    if record["result"] is not None:
        result = InvestigationView.model_validate(
            record["result"]
        )

    return InvestigationResponse(
        transaction_id=transaction_id,
        attempt=attempt,
        status=record["status"],
        result=result,
        error_message=(
            "Investigation failed."
            if record["status"] == "failed"
            else None
        ),
    )
