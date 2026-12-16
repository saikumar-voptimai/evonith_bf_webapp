"""The twin store for the routes (SV-1.6, #286): ``services.store.twin_store("twin-api")``.

``twin_store`` answers 503 when no database is configured (``BF_TWIN_DB_URL`` / ``DATABASE_URL``); routes that also
work without one take ``optional_twin_store``. A database that cannot be reached answers 503 through the error handler
of ``api.errors``. ``fm_skill_store`` also answers 503 while the store lacks the FurnaceMind skill and job tables
(``twin_0011``, ``services.fm_skills.ready``); ``fm_preference_store`` while it lacks the preference table and the
feedback check (``twin_0012``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends

from api.errors import ApiError
from data.twin.repositories import TwinStore
from services import store as store_service


def optional_twin_store() -> TwinStore | None:
    return store_service.twin_store("twin-api")


def twin_store() -> TwinStore:
    store = optional_twin_store()
    if store is None:
        raise ApiError(503, "The twin store is not configured: set BF_TWIN_DB_URL or DATABASE_URL.")
    return store


def fm_skill_store(store: Annotated[TwinStore, Depends(twin_store)]) -> TwinStore:
    """The twin store with the skill and job tables of ``twin_0011`` (the routes of skills and scheduled jobs)."""
    from services import fm_skills

    if not fm_skills.ready(store):
        raise ApiError(
            503,
            "FurnaceMind skills and scheduled jobs need the twin store at twin_0011: run alembic -n twin upgrade head.",
        )
    return store


def fm_preference_store(store: Annotated[TwinStore, Depends(twin_store)]) -> TwinStore:
    """The twin store with the preference table and the feedback check of ``twin_0012`` (``/api/fm/preferences``,
    ``/api/fm/feedback``)."""
    if not store.fm.has_review():
        raise ApiError(
            503, "FurnaceMind preferences need the twin store at twin_0012: run alembic -n twin upgrade head."
        )
    return store
