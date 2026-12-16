"""AI credits (``services.billing``, user decisions 16 Dec 2026): the month's credits, what each piece of AI work used,
the rates, and the month's total (administrators).

Every AI model call and embedding search of the app's AI work (questions, quick skills, scheduled-job runs, shift
report narratives, optimiser commentaries, feedback checks) uses credits from the month's budget (10,000 credits, IST
calendar month), kept in the Neon schema ``billing``. Credits only: no money. When the month's credits are used up,
new AI work is refused with 402 (``Credits used up``).

Every signed-in user reads the month's summary, the use by feature and by day, the rates and their own operations;
administrators also see the use by person and everyone's operations, and set the month's total (audited
``credits.budget``). Without a ledger (``BF_BILLING_DB_URL`` not set, or ``BF_BILLING_MODE=off``) the summary says
``configured: false`` and nothing is counted. No model names in any view.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

from api.auth import auth_state, client_address, require_role
from api.errors import ApiError
from data.twin.repositories import Actor
from services import billing
from services.auth import Principal

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/credits", tags=["credits"], dependencies=[Depends(require_role("user"))])

Month = Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}$", description="IST calendar month YYYY-MM; default now")]
#: Work every signed-in user sees in the app (a job's runs, the reports, the commentaries): its credits too.
SHARED_FEATURES = frozenset({"job.run", "report.narrative", "optimiser.commentary"})
UNREACHABLE = "The credits ledger cannot be reached now; try again shortly."


class BudgetChange(BaseModel):
    model_config = {"extra": "forbid"}

    total: float = Field(..., ge=0, le=10_000_000, description="This month's credits in all")
    note: str = Field("", max_length=500, description="Why (shown in the month's budget entries)")


def _principal(request: Request) -> Principal:
    return request.state.principal


def _is_admin(principal: Principal) -> bool:
    return principal.role == "admin"


async def _read[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """A ledger read in a thread; 503 when Neon does not answer."""
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except SQLAlchemyError as exc:
        log.warning("credits ledger not read: %s", str(exc).splitlines()[0][:300])
        raise ApiError(503, UNREACHABLE) from exc


@router.get("/summary", response_model=billing.CreditsSummary, summary="This month's credits (the top bar's badge)")
async def summary() -> billing.CreditsSummary:
    """Credits of the month, used and left, the share used and its status (``notice`` from 50 %, ``warning`` from
    80 %, ``used_up`` at 100 %), and when the next month's credits are granted."""
    return await _read(billing.summary)


@router.get("", response_model=billing.CreditsView, summary="The month's credits by feature, day and person")
async def credits(request: Request, month: Month = None) -> billing.CreditsView:
    """The AI control page's Credits tab: the summary, the use by feature (with the refusals) and by day, the rates
    with the month's typical question per level, and the month's grant and changes. ``by_person``: administrators
    only."""
    return await _read(billing.credits_view, admin=_is_admin(_principal(request)), month=month)


@router.get("/rates", response_model=billing.RatesView, summary="What AI work costs in credits")
async def rates() -> billing.RatesView:
    """Credits per 1,000 input and output tokens of each reasoning level (Fast, Medium, High reasoning), the least a
    call costs, the fixed credits of one embedding search, and this month's median question per level."""
    return await _read(billing.rates_view)


@router.get("/operations", response_model=billing.OperationPage, summary="What each piece of AI work used")
async def operations(
    request: Request,
    month: Month = None,
    feature: Annotated[str | None, Query(max_length=40, description="chat.question, job.run, ...")] = None,
    group_id: Annotated[
        str | None, Query(max_length=128, description="A scheduled job's id: its runs; a conversation's id")
    ] = None,
    mine: Annotated[bool, Query(description="Administrators: only their own")] = False,
    before: Annotated[int | None, Query(ge=1, description="next_before of the previous page")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> billing.OperationPage:
    """Newest first. A user sees their own operations; an administrator everyone's (``mine`` for their own)."""
    principal = _principal(request)
    own = mine or not _is_admin(principal)
    return await _read(
        billing.operations,
        actor_id=principal.user_id if own and principal.user_id else None,
        actor=principal.username if own and not principal.user_id else None,
        month=month,
        feature=feature,
        group_id=group_id,
        before=before,
        limit=limit,
    )


@router.get(
    "/operations/{key:path}", response_model=billing.OperationDetail, summary="One piece of AI work, call by call"
)
async def operation(
    request: Request, key: Annotated[str, Path(max_length=160, description="e.g. chat:<conversation>:<turn>")]
) -> billing.OperationDetail:
    """Each AI model call (its step, level and tokens) and each embedding search of the work, with its credits, and
    the credits by step of a scheduled job's run. A user reads their own work and the work everyone sees (job runs,
    report narratives, commentaries); an administrator any."""
    found = await _read(billing.operation_detail, key)
    principal = _principal(request)
    if found is None:
        raise ApiError(404, "No AI work with this key in the credits ledger.")
    if not _is_admin(principal) and found.feature not in SHARED_FEATURES:
        actor = await _read(billing.operation_actor, key)
        if actor is None or actor != principal.username:
            raise ApiError(404, "No AI work with this key in the credits ledger.")
    return found


@router.put(
    "/budget",
    response_model=billing.CreditsSummary,
    summary="Set this month's credits",
    dependencies=[Depends(require_role("admin"))],
)
async def set_budget(request: Request, body: BudgetChange) -> billing.CreditsSummary:
    """Set this month's credits in all (administrators): written as an adjustment of the difference, with its audit
    row ``credits.budget``. Next month starts again from the configured monthly credits."""
    if billing.ledger() is None:
        raise ApiError(503, "The credits ledger is not configured (BF_BILLING_DB_URL).")
    principal = _principal(request)
    actor = Actor(
        name=principal.username,
        role=principal.role,
        client_ip=client_address(request, auth_state(request).settings.trusted_proxy_set),
    )
    try:
        return await _read(billing.set_month_credits, actor, body.total, body.note)
    except ValueError as exc:
        raise ApiError(422, str(exc)) from exc
