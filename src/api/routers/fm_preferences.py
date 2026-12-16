"""FurnaceMind preferences and feedback (``services.fm_preferences``, user decisions 16 Dec 2026).

A preference says how a person, or the whole plant, wants the AI answers; every AI answer gets the ones in force (chat
questions, quick skills and scheduled jobs the plant's and the asker's or the job owner's, an optimiser commentary the
plant's and the requester's, a shift report's narrative the plant's). Everyone reads the plant's and writes, changes,
turns off and deletes their own; supervisors and administrators write the plant's and make a personal one
plant-wide. A thumbs-down note the AI check finds general becomes a preference of its author (``source`` feedback).
Every change is audited (``fm.preference.create`` / ``update`` / ``delete`` / ``plant``).

``GET /api/fm/feedback``: the signed-in user's ratings with what the check decided; supervisors and administrators
may ask for everyone's (``everyone=true``). Times are UTC.
"""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, Request, Response

from api.auth import auth_state, client_address, require_role
from api.errors import ApiError
from api.store import fm_preference_store
from data.twin.repositories import Actor, NotFound, TwinStore
from services import fm_preferences as svc
from services.auth import Principal

router = APIRouter(prefix="/api/fm", tags=["furnacemind"], dependencies=[Depends(require_role("user"))])
SUPERVISOR = [Depends(require_role("supervisor"))]

PreferenceId = Annotated[int, Path(ge=1, description="Preference id")]
Store = Annotated[TwinStore, Depends(fm_preference_store)]


def _principal(request: Request) -> Principal:
    return request.state.principal


def _actor(request: Request) -> Actor:
    principal = _principal(request)
    return Actor(
        name=principal.username,
        role=principal.role,
        client_ip=client_address(request, auth_state(request).settings.trusted_proxy_set),
    )


def _refused(exc: Exception) -> ApiError:
    if isinstance(exc, svc.NotAllowed):
        return ApiError(403, str(exc))
    if isinstance(exc, NotFound):
        return ApiError(404, "No such preference.")
    return ApiError(422, str(exc), title="Preference refused")


@router.get("/preferences", response_model=svc.PreferenceList, summary="Your preferences and the plant's")
async def list_preferences(request: Request, store: Store) -> svc.PreferenceList:
    """Your own preferences and the plant-wide ones, in the order they were written (turned-off ones included)."""
    return await asyncio.to_thread(svc.list_preferences, store, _actor(request))


@router.post(
    "/preferences",
    response_model=svc.PreferenceView,
    status_code=201,
    summary="Add a preference",
    responses={403: {"description": "A plant-wide one, by a user"}, 422: {"description": "Empty, or the limit"}},
)
async def create_preference(body: svc.PreferenceSave, request: Request, store: Store) -> svc.PreferenceView:
    """A personal preference (yours), or a plant-wide one (supervisors and administrators)."""
    try:
        return await asyncio.to_thread(svc.create, store, _actor(request), body, owner_id=_principal(request).user_id)
    except (svc.PreferenceError, svc.NotAllowed) as exc:
        raise _refused(exc) from exc


@router.patch(
    "/preferences/{pref_id}",
    response_model=svc.PreferenceView,
    summary="Change or turn off a preference",
    responses={403: {"description": "Not yours"}, 404: {"description": "No such preference"}},
)
async def change_preference(
    pref_id: PreferenceId, body: svc.PreferenceChange, request: Request, store: Store
) -> svc.PreferenceView:
    """Change the text, or turn it off or on: your own; a plant-wide one, supervisors and administrators."""
    try:
        return await asyncio.to_thread(svc.change, store, _actor(request), pref_id, body)
    except (svc.PreferenceError, svc.NotAllowed, NotFound) as exc:
        raise _refused(exc) from exc


@router.delete(
    "/preferences/{pref_id}",
    status_code=204,
    response_class=Response,
    summary="Delete a preference",
    responses={403: {"description": "Not yours"}, 404: {"description": "No such preference"}},
)
async def delete_preference(pref_id: PreferenceId, request: Request, store: Store) -> Response:
    try:
        await asyncio.to_thread(svc.delete, store, _actor(request), pref_id)
    except (svc.NotAllowed, NotFound) as exc:
        raise _refused(exc) from exc
    return Response(status_code=204)


@router.post(
    "/preferences/{pref_id}/plant",
    response_model=svc.PreferenceView,
    summary="Make a preference plant-wide",
    dependencies=SUPERVISOR,
    responses={404: {"description": "No such preference"}, 422: {"description": "Plant-wide already, or the limit"}},
)
async def make_plant(pref_id: PreferenceId, request: Request, store: Store) -> svc.PreferenceView:
    """A personal preference becomes everyone's (and the shift reports'); its owner's copy is the plant's now."""
    try:
        return await asyncio.to_thread(svc.make_plant, store, _actor(request), pref_id)
    except (svc.PreferenceError, svc.NotAllowed, NotFound) as exc:
        raise _refused(exc) from exc


@router.get("/feedback", response_model=list[svc.FeedbackItem], summary="Ratings of FurnaceMind answers")
async def list_feedback(
    request: Request,
    store: Store,
    everyone: Annotated[bool, Query(description="Everyone's (supervisors and administrators)")] = False,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[svc.FeedbackItem]:
    """Your ratings, newest first, each with its question and what the AI check decided about a thumbs-down note."""
    principal = _principal(request)
    if everyone and principal.role not in svc.EDITORS:
        raise ApiError(403, "Only supervisors and administrators read everyone's feedback.")
    author = None if everyone else principal.username
    return await asyncio.to_thread(svc.recent_feedback, store, author=author, limit=limit)
