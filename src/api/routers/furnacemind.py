"""FurnaceMind conversations: create, list, read, and ask with the answer streamed as server-sent events (SV-5.1, #312).

The agent is page 7's (``agents.furnacemind.turn``) run by ``services.furnacemind``; conversations and messages are
stored in the twin store (``twin.fm_conversation``, ``twin.fm_message``), so they survive a restart of the API. A
conversation belongs to the user who created it; an administrator may read any. Times are UTC.

SV-5.2 (#313), for the SPA page: page 7's quick skills (``GET /api/fm/skills``; ask with ``skill`` instead of
``content``), the full DataFrame of a dataset artifact as CSV while this process holds it, and the owner's feedback on
an answer (rating and comment, ``twin.fm_feedback``, audited as ``fm.feedback``).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Path, Query, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from agents.llm.meter import CreditsUsedUp
from api.auth import auth_state, client_address, require_role
from api.errors import ApiError
from api.routers.jobs import optional_job_store
from api.store import optional_twin_store, twin_store
from data.twin.repositories import Actor, NotFound, TwinStore
from services import fm_preferences
from services import furnacemind as fm
from services.auth import Principal
from services.jobs import JobStore

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/fm", tags=["furnacemind"], dependencies=[Depends(require_role("user"))])

SSE_HEADERS = {"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}
MAX_QUESTION_CHARS = 8_000


class EventStreamResponse(StreamingResponse):
    """A server-sent-event stream; documents its event model under ``text/event-stream``."""

    media_type = "text/event-stream"


class ConversationCreate(BaseModel):
    model_config = {"extra": "forbid"}

    title: str = Field("", max_length=200, description="Title; empty: the first question becomes the title")
    reasoning_level: fm.ReasoningLevel | None = Field(
        None, description="OpenRouter reasoning profile (default: the configured default, Medium)"
    )


class MessageCreate(BaseModel):
    model_config = {"extra": "forbid"}

    content: str = Field("", max_length=MAX_QUESTION_CHARS, description="The question (Markdown); empty with a skill")
    skill: str | None = Field(
        None,
        max_length=64,
        description="Slug of a quick skill (GET /api/fm/skills) to run instead of a typed question; its prompt "
        "becomes the question",
    )
    skill_collection: Literal["quick", "library"] = Field(
        "quick", description="library: a skill of the scheduled jobs' library (supervisor; trying it out)"
    )
    skill_version: int | None = Field(
        None, ge=1, description="A version of the skill instead of the published one, e.g. its draft (supervisor)"
    )
    reasoning_level: fm.ReasoningLevel | None = Field(
        None, description="Reasoning profile of this turn (default: the conversation's)"
    )

    @model_validator(mode="after")
    def _question_or_skill(self) -> MessageCreate:
        if bool(self.content.strip()) == bool(self.skill):
            raise ValueError("Give either a question (content) or a quick skill (skill).")
        return self

    @property
    def trial(self) -> bool:
        """A library skill or a version other than the published one: what an editor tries before publishing."""
        return bool(self.skill) and (self.skill_collection != "quick" or self.skill_version is not None)


class FeedbackSave(BaseModel):
    model_config = {"extra": "forbid"}

    rating: Literal["up", "down"] = Field(..., description="up: the answer was useful; down: it needs work")
    comment: str = Field("", max_length=fm.FEEDBACK_COMMENT_CHARS, description="What was right or wrong (optional)")


def _principal(request: Request) -> Principal:
    return request.state.principal


def _conversation_id(value: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError as exc:
        raise ApiError(404, "No FurnaceMind conversation with this id.") from exc


def _visible(row: Any, principal: Principal, *, write: bool = False) -> Any:
    """The conversation when ``principal`` may read it (owner or admin) or write to it (owner only); else 404."""
    if row is None or (row.owner != principal.username and (write or principal.role != "admin")):
        raise ApiError(404, "No FurnaceMind conversation with this id.")
    return row


@router.post("/conversations", response_model=fm.FmConversation, status_code=201, summary="Start a conversation")
def create_conversation(
    body: ConversationCreate, request: Request, store: Annotated[TwinStore, Depends(twin_store)]
) -> fm.FmConversation:
    """An empty conversation owned by the signed-in user; ask with POST /api/fm/conversations/{id}/messages."""
    principal = _principal(request)
    return fm.create_conversation(
        store,
        owner=principal.username,
        owner_id=principal.user_id,
        reasoning_level=body.reasoning_level,
        title=body.title,
    )


@router.get("/conversations", response_model=list[fm.FmConversationSummary], summary="My conversations")
def list_conversations(
    request: Request,
    store: Annotated[TwinStore, Depends(twin_store)],
    limit: Annotated[int, Query(ge=1, le=100, description="Conversations, count")] = 30,
) -> list[fm.FmConversationSummary]:
    """The signed-in user's conversations, most recently updated first."""
    return fm.recent_conversations(store, _principal(request).username, limit=limit)


@router.get("/conversations/{conversation_id}", response_model=fm.FmConversation, summary="A conversation")
def get_conversation(
    conversation_id: str, request: Request, store: Annotated[TwinStore, Depends(twin_store)]
) -> fm.FmConversation:
    """Every message with its parts (tool calls and results, Plotly figure JSON, dataset previews), oldest first."""
    key = _conversation_id(conversation_id)
    _visible(store.fm.get(key), _principal(request))
    view = fm.load_conversation(store, str(key))
    if view is None:
        raise ApiError(404, "No FurnaceMind conversation with this id.")
    return view


@router.get("/skills", response_model=fm.FmSkillList, summary="Quick skills")
def list_skills(store: Annotated[TwinStore | None, Depends(optional_twin_store)]) -> fm.FmSkillList:
    """The quick buttons above the chat input, in their order: the published quick skills (``/api/fm/skill-files``),
    else, without a twin store, page 7's (the skills table over the code's), with the text a click shows at the
    default shift (IST)."""
    try:
        return fm.list_skills(store)
    except Exception as exc:  # noqa: BLE001 - the skill stack (engine, its parameters) cannot load
        raise ApiError(503, f"FurnaceMind skills are not available: {type(exc).__name__}: {exc}") from exc


@router.put(
    "/conversations/{conversation_id}/messages/{seq}/feedback",
    response_model=fm.FmFeedback,
    summary="Rate an answer",
    responses={404: {"description": "No such conversation of the user, or message seq is not an answer"}},
)
async def save_feedback(
    conversation_id: str,
    body: FeedbackSave,
    request: Request,
    store: Annotated[TwinStore, Depends(twin_store)],
    jobs: Annotated[JobStore | None, Depends(optional_job_store)],
    seq: Annotated[int, Path(ge=1, description="Position of the answer in the conversation, 1-based")],
) -> fm.FmFeedback:
    """The owner's rating (up / down) and comment on one answer; a later save replaces it. Each save writes its audit
    row (``fm.feedback``, the values before and after) in the same transaction. The feedback goes into the
    conversation's next answers; a thumbs-down with a note is also checked by the AI (job ``fm.feedback_review``,
    ``review_pending`` until it answers): a general wish becomes the author's preference (``/api/fm/preferences``)."""
    principal = _principal(request)
    key = _conversation_id(conversation_id)
    _visible(await asyncio.to_thread(store.fm.get, key), principal, write=True)
    actor = Actor(
        name=principal.username,
        role=principal.role,
        client_ip=client_address(request, auth_state(request).settings.trusted_proxy_set),
    )
    try:
        saved = await asyncio.to_thread(
            fm.save_feedback,
            store,
            str(key),
            seq,
            actor,
            rating=body.rating,
            comment=body.comment,
            author_id=principal.user_id,
        )
    except NotFound as exc:
        raise ApiError(404, f"Message {seq} of this conversation is not an answer.") from exc
    if saved.review_pending:
        if jobs is None or not await asyncio.to_thread(store.fm.has_review):
            return saved.model_copy(update={"review_pending": False})
        params = {"conversation_id": str(key), "seq": seq, "checked": saved.updated_at.isoformat()}
        try:
            await jobs.submit(fm_preferences.REVIEW_KIND, params, principal.username)
        except Exception:  # noqa: BLE001 - the feedback is saved; it still goes into the next answer
            log.warning("feedback check of %s/%s not queued", key, seq, exc_info=True)
            return saved.model_copy(update={"review_pending": False})
    return saved


@router.get(
    "/conversations/{conversation_id}/datasets/{artifact_id}/csv",
    summary="Download a dataset (CSV)",
    response_class=Response,
    responses={
        200: {"content": {"text/csv": {}}, "description": "The full DataFrame with its index (page 7's download)"},
        404: {"description": "Not held by this API process (restart, another process, or replaced since)"},
    },
)
async def dataset_csv(
    conversation_id: str,
    request: Request,
    store: Annotated[TwinStore, Depends(twin_store)],
    artifact_id: Annotated[str, Path(pattern=r"^[0-9a-f]{1,32}$", description="artifact_id of the dataset part")],
) -> Response:
    """The full DataFrame of a dataset artifact (the part shows only its first rows), while this process holds it."""
    key = _conversation_id(conversation_id)
    _visible(await asyncio.to_thread(store.fm.get, key), _principal(request))
    held = await asyncio.to_thread(fm.dataset_csv, str(key), artifact_id)
    if held is None:
        raise ApiError(404, "The API no longer holds this dataset; download the preview or ask again.")
    name, text = held
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name) or "dataset.csv"
    return Response(
        text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe}"', "Cache-Control": "no-store"},
    )


@router.post(
    "/conversations/{conversation_id}/messages",
    summary="Ask (answer streamed as text/event-stream)",
    response_class=EventStreamResponse,
    responses={
        200: {
            "model": fm.FmStreamEvent,
            "description": "Server-sent events, one FmStreamEvent per event (``event:`` is its type): message.user "
            "(the stored question), token, tool.call, tool.result, artifact (Plotly figure or dataset preview), then "
            "message.assistant (the stored answer) or error.",
        },
        409: {"description": "A turn of this conversation is running"},
        422: {"description": "Neither or both of content and skill, or a skill that is not active"},
        503: {"description": "The twin store or the agent (LLM, Qdrant settings) is not available"},
    },
)
async def post_message(
    conversation_id: str, body: MessageCreate, request: Request, store: Annotated[TwinStore, Depends(twin_store)]
) -> EventStreamResponse:
    """Store the question, run page 7's agent on the conversation (the model call streamed; tools in a worker
    thread) and stream its progress. The answer is stored when the turn completes, also if the client disconnects.
    One turn per conversation at a time. With ``skill`` the quick skill runs first in the turn thread and its prompt is
    stored as the question (``message.user`` follows once it is stored)."""
    principal = _principal(request)
    if body.trial and principal.role not in ("supervisor", "admin"):
        raise ApiError(403, "Trying a library skill or an unpublished version needs the supervisor role.")
    key = _conversation_id(conversation_id)
    row = _visible(await asyncio.to_thread(store.fm.get, key), principal, write=True)
    skill = (
        fm.SkillPick(slug=body.skill, collection=body.skill_collection, version=body.skill_version)
        if body.skill
        else None
    )
    try:
        turn = await asyncio.to_thread(
            fm.begin_turn,
            store,
            row,
            content=body.content,
            reasoning_level=body.reasoning_level,
            user_id=principal.user_id,
            skill=skill,
        )
    except fm.UnknownSkill as exc:
        which = f" version {body.skill_version}" if body.skill_version else ""
        raise ApiError(
            422, f"No live {body.skill_collection} skill '{body.skill}'{which}; list them with GET /api/fm/skills."
        ) from exc
    except fm.Busy as exc:
        raise ApiError(409, "A turn of this conversation is running; wait for its answer.") from exc
    except fm.NotConfigured as exc:
        raise ApiError(503, f"FurnaceMind is not available: {exc}") from exc
    except CreditsUsedUp as exc:
        raise ApiError(402, str(exc), title="Credits used up") from exc
    return EventStreamResponse(fm.start_turn(store, turn), headers=SSE_HEADERS)
