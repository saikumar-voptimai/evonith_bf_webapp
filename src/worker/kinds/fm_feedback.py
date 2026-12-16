"""The AI check of a thumbs-down note in the worker (``services.fm_preferences``, 16 Dec 2026).

fm.feedback_review  one Fast model call on the note, the question and the answer's start: a general wish becomes a
                    personal preference of the note's author; the decision is stored on the feedback (``review``).
                    Submitted by ``PUT /api/fm/conversations/{id}/messages/{seq}/feedback`` when a thumbs-down has a
                    note; a save that replaced the note meanwhile has its own check, so this one stops.
"""

from __future__ import annotations

import asyncio
from typing import Any

from services import fm_preferences
from services.jobs import FmFeedbackReviewParams
from services.store import twin_store
from worker.runtime import JobContext, handles


@handles(fm_preferences.REVIEW_KIND)
async def review_feedback(job: JobContext, params: FmFeedbackReviewParams) -> dict[str, Any]:
    store = await asyncio.to_thread(twin_store, "twin-worker")
    if store is None:
        raise RuntimeError("no twin store: the feedback check needs BF_TWIN_DB_URL or DATABASE_URL")
    await job.progress(0.1, "Checking the note", force=True)
    review = await asyncio.to_thread(
        fm_preferences.review_feedback, store, params.conversation_id, params.seq, checked=params.checked
    )
    if review is None:
        return {"decision": None, "reason": "The note was changed or removed since; nothing to check."}
    return review.model_dump(mode="json")
