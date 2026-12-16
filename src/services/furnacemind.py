"""FurnaceMind agent service (SV-5.1, #312): conversations in the twin store, turns streamed as server-sent events.

The service holds no conversation state of its own: conversations and messages are rows of ``twin.fm_conversation``
and ``twin.fm_message`` (``data.twin``), so any API process can continue any conversation, also after a restart.
A turn is page 7's turn (``agents.furnacemind.turn.run_turn``):

1. the user message is stored (``seq`` n);
2. the history replayed to the model is page 7's: the stored messages expanded into page 7's chat entries (an
   answer's figure and dataset count as entries) and the last ``memory_summary_message_window`` entries kept
   (``turn.history_to_messages``);
3. the LangGraph tool loop runs in a thread of this module's pool (the model call is streamed; the tools fetch data
   and execute the plot sandbox there, never on the event loop), with the conversation's tool state bound;
4. tool calls, tool results, Plotly figures (JSON) and dataset previews are streamed as they happen and stored, in
   the same order, as the ``parts`` of the assistant message (``seq`` n + 1).

The tools' working state (fetched DataFrames by dataset id, the active DataFrame and figure) is kept per
conversation in this process (the last ``STATE_CONVERSATIONS`` conversations); after a restart a follow-up question
that names an earlier dataset id fetches it again (the model is told the id is unknown). One turn per conversation
at a time (409 otherwise).

SV-5.2 (#313), for the SPA page:

* quick skills (``list_skills``; a turn started with ``skill``): page 7's ``SkillRegistry`` over its ``SkillEngine``
  (the database skills, else the built-in ones). The skill runs in the turn thread on the conversation's tool state;
  its prompt is stored as the question (``meta.display`` the text the chat shows) and its context enters the system
  prompt, as on page 7;
* the full DataFrame of a dataset artifact as CSV (``dataset_csv``, page 7's ``to_csv(index=True)``) while this
  process holds it (``artifact_id`` of the part; the newest ``FRAMES_PER_CONVERSATION`` per conversation);
* the owner's feedback on an answer (``save_feedback``: rating up / down and a comment in ``twin.fm_feedback``, with
  its audit row ``fm.feedback``).

Imports of the agent stack (LangGraph, Plotly, pandas, the OpenRouter client, the tools) are deferred to the first
turn: the API starts without them, and ``utils.settings`` (which validates the LLM and Qdrant settings when imported)
is only read when a turn runs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from agents.llm import meter
from data.twin.repositories import Actor, NotFound, TwinStore, stored_review
from services import billing, fm_preferences, model_names
from services.twin_views import utc
from utils import demo

log = logging.getLogger(__name__)

ReasoningLevel = Literal["Low", "Medium", "High"]
REASONING_LEVELS: tuple[str, ...] = ("Low", "Medium", "High")

#: Conversations whose tool state (DataFrames, figure) this process keeps.
STATE_CONVERSATIONS = 32
#: Turns running at once in this process (threads of the turn pool).
MAX_TURNS = 4
#: Characters of a tool result kept in its part (the model receives the whole result).
TOOL_RESULT_CHARS = 8_000
#: A figure larger than this (JSON, bytes) is stored without its data (``omitted``).
FIGURE_MAX_BYTES = 5_000_000
#: Rows of a dataset preview, and the cells (rows x columns) a preview may hold.
PREVIEW_ROWS = 50
PREVIEW_MAX_CELLS = 20_000
#: Page 7's history window when ``utils.settings`` cannot be read (``MEMORY_SUMMARY_MESSAGE_WINDOW``).
DEFAULT_HISTORY_WINDOW = 8
#: DataFrames of dataset artifacts held per conversation for the CSV download (the newest ones).
FRAMES_PER_CONVERSATION = 12
#: Key of those DataFrames in the conversation's tool state.
FRAMES_KEY = "fm_api_frames"
#: Characters of a feedback comment.
FEEDBACK_COMMENT_CHARS = 2_000
#: Chat entries before a skill click that the skill-context retrieval reads (page 7: 3).
SKILL_RECENT_MESSAGES = 3
#: The newest ratings of the conversation's answers the next turn reads, and the characters of each note and question.
FEEDBACK_IN_PROMPT = 6
FEEDBACK_NOTE_CHARS = 300
QUESTION_CHARS = 100
#: Failed tools of the previous answer the next turn reads, and the characters of each error.
FAILED_TOOLS_IN_PROMPT = 5
FAILED_TOOL_CHARS = 240
#: A tool's own catch returns its error as text ("fetch_ml_data Error: ...", "Fetch Error: ...").
TOOL_ERROR_TEXT = re.compile(r"^(?:[\w-]+ ){0,2}Error\b")


# ---------------------------------------------------------------------------------------------------------- views


class TextPart(BaseModel):
    type: Literal["text"] = "text"
    text: str = Field(..., description="Final answer of the turn (Markdown)")


class ToolCallPart(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    call_id: str | None = Field(None, description="Id of the call, pairs the call with its result")
    name: str = Field(..., description="Tool name, e.g. fetch_ml_data")
    arguments: dict[str, Any] = Field(default_factory=dict, description="Arguments the model passed")
    label: str = Field("", description="Progress text shown while the tool runs")


class ToolResultPart(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    call_id: str | None = Field(None, description="Id of the call")
    name: str = Field(..., description="Tool name")
    ok: bool = Field(..., description="False when the tool raised (content is then the error)")
    content: str = Field(..., description=f"Tool output returned to the model, at most {TOOL_RESULT_CHARS} characters")
    chars: int = Field(..., description="Length of the full tool output, characters")
    truncated: bool = Field(..., description="True when content is shorter than the full output")


class PlotlyPart(BaseModel):
    type: Literal["plotly"] = "plotly"
    figure: dict[str, Any] | None = Field(None, description="Plotly figure JSON (data, layout); null when omitted")
    bytes: int = Field(..., description="Size of the figure JSON, bytes")
    omitted: bool = Field(False, description=f"True when the figure exceeds {FIGURE_MAX_BYTES} bytes and is not kept")


class DatasetPreview(BaseModel):
    columns: list[str] = Field(..., description="Column names")
    index: list[Any] = Field(..., description="Row labels (ISO 8601 times for a time index, IST as the tool gave)")
    data: list[list[Any]] = Field(..., description="Rows of values in the columns' own units; null for missing")


class DatasetPart(BaseModel):
    type: Literal["dataset"] = "dataset"
    dataset_id: str = Field("", description="Dataset id the tools return to the model")
    artifact_id: str = Field(
        "",
        description="Key of the full DataFrame for the CSV download while the API process that ran the turn holds it "
        "(GET /api/fm/conversations/{id}/datasets/{artifact_id}/csv); empty before SV-5.2",
    )
    rows: int = Field(..., description="Rows of the dataset, count")
    columns: int = Field(..., description="Columns of the dataset, count")
    meta: dict[str, Any] = Field(default_factory=dict, description="Source, window and resampling of the dataset")
    preview_rows: int = Field(..., description="Rows in the preview, count (first rows of the dataset)")
    preview: DatasetPreview | None = Field(None, description="First rows; null when they cannot be serialised")


MessagePart = Annotated[
    TextPart | ToolCallPart | ToolResultPart | PlotlyPart | DatasetPart,
    Field(discriminator="type"),
]


class FmFeedback(BaseModel):
    rating: Literal["up", "down"] = Field(..., description="Rating of the answer: up (useful) or down (needs work)")
    comment: str = Field("", description="What was right or wrong with the answer")
    author: str = Field(..., description="Username of the rater (the conversation's owner)")
    updated_at: datetime = Field(..., description="UTC, time of the last save")
    review: fm_preferences.FeedbackReview | None = Field(
        None, description="What the AI check decided about a thumbs-down note; null: not checked (yet)"
    )
    review_pending: bool = Field(False, description="A thumbs-down note waits for the AI check")


class FmMessage(BaseModel):
    seq: int = Field(..., description="Position in the conversation, 1-based")
    role: Literal["user", "assistant"]
    content: str = Field(..., description="Text replayed to the model (user question or final answer)")
    parts: list[MessagePart] = Field(default_factory=list, description="What the answer showed, in order")
    status: Literal["complete", "failed"] = Field(..., description="failed: the model was unavailable")
    created_at: datetime = Field(..., description="UTC")
    meta: dict[str, Any] = Field(
        default_factory=dict,
        description="Reasoning level, model status and error, duration_s (s), tool_calls (count); a quick skill's "
        "question: skill (slug) and display (the text the chat shows instead of the prompt). No model id "
        "(services.model_names)",
    )
    feedback: FmFeedback | None = Field(None, description="The owner's feedback on an answer; null when not given")
    credits: float | None = Field(
        None,
        description="Credits the answer used (its AI model calls and embedding searches); null: not counted (the "
        "credits are off, or an answer of before 16 Dec 2026)",
    )
    billing_key: str | None = Field(
        None, description="The credits ledger's operation of the answer (GET /api/credits/operations/{key})"
    )


class FmConversationSummary(BaseModel):
    id: str = Field(..., description="Conversation id (UUID)")
    title: str = Field(..., description="First user message, shortened; empty before it")
    reasoning_level: ReasoningLevel = Field(..., description="OpenRouter reasoning profile of the conversation")
    owner: str = Field(..., description="Username of the creator")
    created_at: datetime = Field(..., description="UTC")
    updated_at: datetime = Field(..., description="UTC, time of the last message")
    message_count: int = Field(..., description="Messages in the conversation, count")


class FmConversation(FmConversationSummary):
    messages: list[FmMessage] = Field(default_factory=list, description="Every message, oldest first")
    running: bool = Field(False, description="True while a turn runs in this API process")


class FmSkill(BaseModel):
    slug: str = Field(..., description="Key sent as ``skill`` to start a turn")
    name: str = Field(..., description="Button label")
    description: str = Field("", description="What the skill does")
    display: str = Field(..., description="Text the chat shows for the click (the shift filled in)")
    version: int | None = Field(None, description="Published version the button runs; null: page 7's skill")
    analysis: str | None = Field(None, description="Plant analysis that computes its numbers; null: a question")


class FmSkillList(BaseModel):
    skills: list[FmSkill] = Field(default_factory=list, description="Active quick skills in their order")
    source: Literal["store", "database", "built_in"] = Field(
        ...,
        description="store: the published quick buttons (services.fm_skills); without a twin store page 7's: "
        "database (the furnace_mind.skills table) or built_in (the code's)",
    )
    shift_date: date = Field(..., description="IST date of the shift the shift skills compare (page 7's default)")
    shift_label: str = Field(..., description="Letter of that shift: A 06:00-14:00, B 14:00-22:00, C 22:00-06:00 IST")


class FmUserMessageEvent(BaseModel):
    type: Literal["message.user"] = "message.user"
    conversation_id: str
    message: FmMessage


class FmTokenEvent(BaseModel):
    type: Literal["token"] = "token"
    step: int = Field(..., description="Model call of the turn, 0-based (tool rounds in between)")
    text: str = Field(..., description="Visible content as it streams (reasoning blocks removed)")


class FmToolCallEvent(BaseModel):
    type: Literal["tool.call"] = "tool.call"
    part: ToolCallPart


class FmToolResultEvent(BaseModel):
    type: Literal["tool.result"] = "tool.result"
    part: ToolResultPart


class FmArtifactEvent(BaseModel):
    type: Literal["artifact"] = "artifact"
    part: PlotlyPart | DatasetPart = Field(..., discriminator="type")


class FmAssistantMessageEvent(BaseModel):
    type: Literal["message.assistant"] = "message.assistant"
    conversation_id: str
    message: FmMessage


class FmErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    status: int = Field(..., description="HTTP status the error would have had")
    title: str
    detail: str | None = None


FmStreamEvent = Annotated[
    FmUserMessageEvent
    | FmTokenEvent
    | FmToolCallEvent
    | FmToolResultEvent
    | FmArtifactEvent
    | FmAssistantMessageEvent
    | FmErrorEvent,
    Field(discriminator="type"),
]


def stream_frame(event: BaseModel) -> str:
    """One server-sent event: ``event`` (the type) and the event as JSON ``data``."""
    return f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"  # type: ignore[attr-defined]


def feedback_view(row: Any, *, now: datetime | None = None) -> FmFeedback:
    review = fm_preferences.review_view(stored_review(row))
    updated = utc(row.updated_at)
    recent = (now or datetime.now(UTC)) - updated < timedelta(seconds=fm_preferences.REVIEW_WAIT_S)
    return FmFeedback(
        rating=row.rating,
        comment=row.comment or "",
        author=row.author,
        updated_at=updated,
        review=review,
        review_pending=review is None and recent and fm_preferences.needs_review(row.rating, row.comment or ""),
    )


def message_view(row: Any, feedback: Any | None = None) -> FmMessage:
    return FmMessage(
        seq=row.seq,
        role=row.role,
        content=row.content or "",
        parts=list(row.parts or []),
        status=row.status,
        created_at=utc(row.created_at),
        meta=model_names.visible_meta(row.meta),
        feedback=None if feedback is None else feedback_view(feedback),
        credits=_credits(row.meta),
        billing_key=(row.meta or {}).get("billing_key"),
    )


def _credits(meta: Mapping[str, Any] | None) -> float | None:
    value = (meta or {}).get("credits")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def conversation_summary(row: Any) -> FmConversationSummary:
    return FmConversationSummary(
        id=str(row.id),
        title=row.title or "",
        reasoning_level=row.reasoning_level,
        owner=row.owner,
        created_at=utc(row.created_at),
        updated_at=utc(row.updated_at),
        message_count=row.message_count,
    )


def conversation_view(row: Any, messages: Iterable[Any], feedback: Iterable[Any] = ()) -> FmConversation:
    by_seq = {f.seq: f for f in feedback}
    return FmConversation(
        **conversation_summary(row).model_dump(),
        messages=[message_view(m, by_seq.get(m.seq)) for m in messages],
        running=is_running(str(row.id)),
    )


# ------------------------------------------------------------------------------------------------------- history


def chat_entries(messages: Iterable[Any]) -> list[dict[str, Any]]:
    """Stored messages as page 7's chat-history entries.

    Page 7 appends, for an answer, the turn's figure and DataFrame entries before the answer text; they count toward
    the history window but are not replayed. The same entries are rebuilt here so the window is page 7's.
    """
    entries: list[dict[str, Any]] = []
    for row in messages:
        if row.role == "assistant":
            kinds = {p.get("type") for p in row.parts or [] if isinstance(p, Mapping)}
            if "plotly" in kinds:
                entries.append({"role": "assistant", "type": "plotly", "content": ""})
            if "dataset" in kinds:
                entries.append({"role": "assistant", "type": "dataframe", "content": ""})
        entries.append({"role": row.role, "type": "text", "content": row.content or "", "metadata": row.meta or {}})
    return entries


# --------------------------------------------------------------------------------------------------------- parts


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def tool_call_part(call_id: str | None, name: str, arguments: Mapping[str, Any], label: str) -> ToolCallPart:
    return ToolCallPart(call_id=call_id, name=name, arguments=_jsonable(dict(arguments)), label=label)


def tool_result_part(call_id: str | None, name: str, result: str, ok: bool) -> ToolResultPart:
    text = str(result)
    return ToolResultPart(
        call_id=call_id,
        name=name,
        ok=ok,
        content=text[:TOOL_RESULT_CHARS],
        chars=len(text),
        truncated=len(text) > TOOL_RESULT_CHARS,
    )


def figure_part(figure: Any) -> PlotlyPart:
    """A Plotly figure as JSON (``plotly.io.to_json``, the figure page 7 renders)."""
    import plotly.io as pio

    text = pio.to_json(figure, validate=False)
    size = len(text.encode("utf-8"))
    if size > FIGURE_MAX_BYTES:
        return PlotlyPart(figure=None, bytes=size, omitted=True)
    return PlotlyPart(figure=json.loads(text), bytes=size)


def dataset_part(frame: Any, meta: Mapping[str, Any], *, artifact_id: str = "") -> DatasetPart:
    """Shape, metadata and the first rows of a DataFrame (page 7 shows its first 50 rows)."""
    n_columns = int(frame.shape[1])
    n_rows = max(1, min(PREVIEW_ROWS, PREVIEW_MAX_CELLS // max(1, n_columns)))
    head = frame.head(n_rows)
    preview: DatasetPreview | None
    try:
        split = json.loads(head.to_json(orient="split", date_format="iso", default_handler=str))
        preview = DatasetPreview(
            columns=[str(c) for c in split.get("columns", [])],
            index=list(split.get("index", [])),
            data=list(split.get("data", [])),
        )
    except Exception:  # noqa: BLE001 - exotic column types: shape and metadata only
        preview = None
    clean_meta = _jsonable(dict(meta))
    return DatasetPart(
        dataset_id=str(clean_meta.get("dataset_id") or ""),
        artifact_id=artifact_id,
        rows=int(frame.shape[0]),
        columns=n_columns,
        meta=clean_meta,
        preview_rows=len(head),
        preview=preview,
    )


# -------------------------------------------------------------------------------------------------- dependencies


@dataclass
class Dependencies:
    """What a turn needs from outside the service; tests replace it (``use``)."""

    #: Chat client for a reasoning level (``OpenRouterClient(reasoning_level=...)``).
    llm: Callable[[str], Any]
    #: Tool schemas (``agents.furnace_tools.get_openai_tool_schemas``).
    tools: Callable[[], list[dict[str, Any]]]
    #: System prompt of a turn.
    system_prompt: Callable[[], str]
    #: Shared objects seeded into every conversation's tool state (vector stores, repositories).
    resources: Callable[[], Mapping[str, Any]]
    #: History window of page 7, entries.
    history_window: Callable[[], int]
    #: Page 7's quick-skill registry (``SkillRegistry`` over ``SkillEngine``). On a skill turn ``system_prompt`` is
    #: called with the keywords ``skill_id`` and ``skill_context``.
    skills: Callable[[], Any] = field(default=lambda: _default_skills())


def _default_llm(level: str) -> Any:
    from agents.llm.llm_client import OpenRouterClient

    return OpenRouterClient(reasoning_level=level)


def _default_tools() -> list[dict[str, Any]]:
    from agents.furnace_tools import get_openai_tool_schemas

    return get_openai_tool_schemas()


def _default_system_prompt(*, skill_id: str | None = None, skill_context: str | None = None) -> str:
    """Page 7's prompt without the per-user layers (memory summary, feedback lessons, semantic memory). A quick-skill
    turn gets the skill prompt instead (``skill_guard.skill_system_prompt``: no tool-routing notes and no live-twin
    routing, user decision 13 Nov 2026), as on page 7."""
    from agents.furnacemind import prompts
    from agents.furnacemind.context import SystemPromptContext
    from agents.furnacemind.turn import system_prompt

    if skill_id:
        from agents.furnacemind.skill_guard import skill_system_prompt

        return skill_system_prompt(skill_context)
    return system_prompt(
        SystemPromptContext(), tool_policy=prompts.TOOL_POLICY, skill_id=skill_id, skill_context=skill_context
    )


#: A shared store that could not be built is built again on the first turn after this many seconds.
RESOURCE_RETRY_S = 60.0


class ResourceCache:
    """Shared stores built once per process. A store whose build fails is left out (the tool that needs it answers
    that it is not initialised) and built again on a later call, at most once per ``retry_s``; page 7's
    ``st.cache_resource`` does not cache a failure either."""

    def __init__(
        self,
        builders: Mapping[str, Callable[[], Any]],
        *,
        retry_s: float = RESOURCE_RETRY_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._builders = dict(builders)
        self._retry_s = retry_s
        self._clock = clock
        self._built: dict[str, Any] = {}
        self._retry_at: dict[str, float] = {}
        self._lock = threading.Lock()

    def __call__(self) -> dict[str, Any]:
        """The stores built so far (a copy), after building each missing store that is due."""
        with self._lock:
            for key, build in self._builders.items():
                if key in self._built:
                    continue
                now = self._clock()
                if now < self._retry_at.get(key, now):
                    continue
                try:
                    self._built[key] = build()
                except Exception as exc:  # noqa: BLE001 - optional store: the turn runs without it
                    self._retry_at[key] = now + self._retry_s
                    log.warning("FurnaceMind %s unavailable (next try in %.0f s): %s", key, self._retry_s, exc)
                else:
                    self._retry_at.pop(key, None)
            return dict(self._built)


def _shift_store() -> Any:
    from agents.memory.vector_store import QdrantVectorStore

    return QdrantVectorStore()


def _knowledge_store() -> Any:
    from agents.embeddings.cloud_embedding import CloudEmbeddingClient
    from agents.memory.knowledge_vector_store import KnowledgeVectorStore

    return KnowledgeVectorStore(CloudEmbeddingClient())


def _relational(name: str) -> Callable[[], Any]:
    def build() -> Any:
        from furnace_data import relational as rel

        engine = rel.build_relational_engine()
        return getattr(rel, name)(rel.build_relational_session_factory(engine))

    return build


#: Page 7's shared stores of this process (vector stores, knowledge repositories).
_default_resources = ResourceCache(
    {
        "shift_store": _shift_store,
        "knowledge_store": _knowledge_store,
        "knowledge_document_repository": _relational("MemoryDocumentRepository"),
        "knowledge_retrieval_trace_repository": _relational("RetrievalTraceRepository"),
    }
)


#: Page 7's skill repository (``furnace_mind.skills``), built once per process; absent without the database.
_skill_repository = ResourceCache({"skill_repository": _relational("SkillRepository")})
_SKILL_ENGINE: Any = None
_SKILL_ENGINE_LOCK = threading.Lock()


def _default_skills() -> Any:
    """Page 7's registry: the database skills, else the built-in ones (``SkillRegistry.available_skills``)."""
    global _SKILL_ENGINE
    from agents.furnacemind.skill_registry import SkillRegistry
    from agents.furnacemind.skills import SkillEngine

    with _SKILL_ENGINE_LOCK:
        if _SKILL_ENGINE is None:
            _SKILL_ENGINE = SkillEngine()
        engine = _SKILL_ENGINE
    return SkillRegistry(engine=engine, repository=_skill_repository().get("skill_repository"))


def _default_history_window() -> int:
    try:
        from utils.settings import settings

        return int(settings.memory_summary_message_window)
    except Exception:  # noqa: BLE001
        return DEFAULT_HISTORY_WINDOW


def default_dependencies() -> Dependencies:
    return Dependencies(
        llm=_default_llm,
        tools=_default_tools,
        system_prompt=_default_system_prompt,
        resources=_default_resources,
        history_window=_default_history_window,
    )


_DEPS: Dependencies | None = None
_DEPS_LOCK = threading.Lock()


def dependencies() -> Dependencies:
    global _DEPS
    with _DEPS_LOCK:
        if _DEPS is None:
            _DEPS = default_dependencies()
        return _DEPS


def use(deps: Dependencies | None) -> None:
    """Replace the dependencies (tests); ``None`` restores the defaults on next use. Also forgets the tool states."""
    global _DEPS
    with _DEPS_LOCK:
        _DEPS = deps
    with _STATES_LOCK:
        _STATES.clear()


_WARM_LOCK = threading.Lock()
_WARM_STARTED = False
#: Modules of the agent stack a turn imports (LangGraph, the tools with pandas and Plotly, the client, the prompt).
AGENT_STACK = ("agents.furnace_tools", "agents.furnacemind.turn", "agents.llm.llm_client", "agents.furnacemind.context")


def warm_up() -> threading.Thread | None:
    """Import the agent stack in a background thread, once per process (the API's start, ``fm_warm_up``).

    The imports are deferred so the API starts without them; the first turn after a start would otherwise wait for
    them (4.4 s on the development laptop) before the model is called. Returns the thread, None when started before.
    """
    global _WARM_STARTED
    with _WARM_LOCK:
        if _WARM_STARTED:
            return None
        _WARM_STARTED = True

    def work() -> None:
        import importlib

        started = time.monotonic()
        try:
            for name in AGENT_STACK:
                importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - the first turn reports it (503) with the same cause
            log.warning("FurnaceMind agent stack not loaded at start: %s: %s", type(exc).__name__, exc)
        else:
            log.info("FurnaceMind agent stack loaded in %.1f s", time.monotonic() - started)

    thread = threading.Thread(target=work, name="furnacemind-warm-up", daemon=True)
    thread.start()
    return thread


def default_reasoning_level() -> str:
    try:
        from utils.settings import normalize_openrouter_reasoning_level, settings

        return normalize_openrouter_reasoning_level(settings.llm.openrouter.default_reasoning_level)
    except Exception:  # noqa: BLE001 - settings not configured: page 7's default profile
        return "Medium"


# ---------------------------------------------------------------------------------------------- tool states, turns


_STATES: OrderedDict[str, dict[str, Any]] = OrderedDict()
_STATES_LOCK = threading.Lock()
_RUNNING: set[str] = set()
_RUNNING_LOCK = threading.Lock()
_POOL: ThreadPoolExecutor | None = None
_POOL_LOCK = threading.Lock()


class Busy(RuntimeError):
    """A turn of this conversation is running."""


def is_running(conversation_id: str) -> bool:
    with _RUNNING_LOCK:
        return conversation_id in _RUNNING


def _pool() -> ThreadPoolExecutor:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(max_workers=MAX_TURNS, thread_name_prefix="furnacemind-turn")
        return _POOL


def tool_state(conversation_id: str, *, user_id: str | None, resources: Mapping[str, Any]) -> dict[str, Any]:
    """The tool state of a conversation in this process (created when missing). The turn's shared resources are
    seeded on every turn, so a store built after the conversation started reaches it."""
    with _STATES_LOCK:
        state = _STATES.get(conversation_id)
        if state is None:
            state = {"fm_conversation_id": conversation_id}
            _STATES[conversation_id] = state
            while len(_STATES) > STATE_CONVERSATIONS:
                _STATES.popitem(last=False)
        else:
            _STATES.move_to_end(conversation_id)
        state.update(resources)
        state["fm_user_id"] = user_id
        return state


def forget_states() -> None:
    """Drop every conversation's tool state (an API restart does the same)."""
    with _STATES_LOCK:
        _STATES.clear()


def create_conversation(
    store: TwinStore,
    *,
    owner: str,
    owner_id: str | None,
    reasoning_level: str | None = None,
    title: str = "",
) -> FmConversation:
    row = store.fm.create(
        owner=owner,
        owner_id=owner_id,
        reasoning_level=reasoning_level or default_reasoning_level(),
        title=" ".join(title.split()),
    )
    return conversation_view(row, [])


def recent_conversations(store: TwinStore, owner: str, *, limit: int = 30) -> list[FmConversationSummary]:
    return [conversation_summary(r) for r in store.fm.recent(owner, limit=limit)]


def load_conversation(store: TwinStore, conversation_id: str) -> FmConversation | None:
    row = store.fm.get(conversation_id)
    if row is None:
        return None
    return conversation_view(row, store.fm.messages(row.id), store.fm.feedback(row.id))


def save_feedback(
    store: TwinStore,
    conversation_id: str,
    seq: int,
    actor: Actor,
    *,
    rating: str,
    comment: str,
    author_id: str | None = None,
) -> FmFeedback:
    """Store the owner's rating and comment on answer ``seq`` with its audit row (``NotFound`` without that answer)."""
    row = store.fm.rate(
        conversation_id,
        seq,
        actor,
        rating=rating,
        comment=comment.strip()[:FEEDBACK_COMMENT_CHARS],
        author_id=author_id,
    )
    return feedback_view(row)


# ----------------------------------------------------------------------------------------------- skills, datasets


class UnknownSkill(ValueError):
    """No active quick skill with this slug."""


def default_shift() -> tuple[date, str]:
    """Page 7's shift for the shift skills (``utils.shift_windows.last_completed_shift``, IST)."""
    from utils.shift_windows import last_completed_shift

    return last_completed_shift()


def list_skills(store: TwinStore | None = None) -> FmSkillList:
    """The quick buttons above the chat input, with the text a click shows at the default shift: the twin store's
    published quick skills (``services.fm_skills``, 12 Dec 2026); without a twin store page 7's (the skills table over
    the code's; also while the store lacks the skill tables, ``fm_skills.ready``)."""
    from services import fm_skills

    if store is not None and fm_skills.ready(store):
        shift_date, shift_label = default_shift()
        values = fm_skills.values_for((shift_date, shift_label))
        return FmSkillList(
            skills=[
                FmSkill(
                    slug=b.slug,
                    name=b.name,
                    description=b.description,
                    display=b.display(values),
                    version=b.version,
                    analysis=b.analysis,
                )
                for b in fm_skills.quick_buttons(store)
            ],
            source="store",
            shift_date=shift_date,
            shift_label=shift_label,
        )
    registry = dependencies().skills()
    definitions = registry.available_skills()
    shift_date, shift_label = default_shift()
    return FmSkillList(
        skills=[
            FmSkill(
                slug=d.slug,
                name=d.name,
                description=d.description or "",
                display=registry.display_text(d, shift_date=shift_date, shift_label=shift_label),
            )
            for d in definitions
        ],
        source="built_in" if registry.using_fallback else "database",
        shift_date=shift_date,
        shift_label=shift_label,
    )


def _hold_frame(state: dict[str, Any], frame: Any, dataset_id: str) -> str:
    """Keep ``frame`` in the conversation's tool state for the CSV download; returns its artifact id."""
    artifact_id = uuid.uuid4().hex[:16]
    with _STATES_LOCK:
        frames: OrderedDict[str, tuple[Any, str]] = state.setdefault(FRAMES_KEY, OrderedDict())
        frames[artifact_id] = (frame, dataset_id)
        while len(frames) > FRAMES_PER_CONVERSATION:
            frames.popitem(last=False)
    return artifact_id


def dataset_csv(conversation_id: str, artifact_id: str) -> tuple[str, str] | None:
    """``(file name, CSV text)`` of a dataset artifact's full DataFrame (page 7: ``to_csv(index=True)``), or None when
    this process does not hold it (another process ran the turn, a restart, or more than ``FRAMES_PER_CONVERSATION``
    datasets since)."""
    with _STATES_LOCK:
        state = _STATES.get(conversation_id)
        held = None if state is None else (state.get(FRAMES_KEY) or {}).get(artifact_id)
    if held is None:
        return None
    frame, dataset_id = held
    return f"{dataset_id or artifact_id}.csv", frame.to_csv(index=True)


class _StreamObserver:
    """Agent observer of the service: converts every event to a stream event and a stored part, in order."""

    wants_tokens = True

    def __init__(self, emit: Callable[[BaseModel], None], state: dict[str, Any] | None = None) -> None:
        self.emit = emit
        self.state = state
        self.parts: list[BaseModel] = []

    def on_token(self, step: int, text: str) -> None:
        self.emit(FmTokenEvent(step=step, text=text))

    def on_tool_call(self, call_id: str | None, name: str, arguments: dict[str, Any], label: str) -> None:
        part = tool_call_part(call_id, name, arguments, label)
        self.parts.append(part)
        self.emit(FmToolCallEvent(part=part))

    def on_tool_result(self, call_id: str | None, name: str, result: str, ok: bool) -> None:
        part = tool_result_part(call_id, name, result, ok)
        self.parts.append(part)
        self.emit(FmToolResultEvent(part=part))

    def on_artifact(self, artifact: Any) -> None:
        try:
            part: PlotlyPart | DatasetPart
            if artifact.kind == "figure":
                part = figure_part(artifact.value)
            else:
                held = ""
                if self.state is not None:
                    held = _hold_frame(self.state, artifact.value, str(artifact.meta.get("dataset_id") or ""))
                part = dataset_part(artifact.value, artifact.meta, artifact_id=held)
        except Exception as exc:  # noqa: BLE001 - an artifact that cannot be serialised is left out, not the answer
            log.warning("FurnaceMind artifact %s not serialised: %s", artifact.kind, exc)
            return
        self.parts.append(part)
        self.emit(FmArtifactEvent(part=part))


class NotConfigured(RuntimeError):
    """The agent stack cannot start (LLM key, Qdrant settings, missing package)."""


@dataclass(frozen=True)
class SkillPick:
    """Which skill a turn runs: a live skill of ``collection`` by slug, its published version or ``version``."""

    slug: str
    collection: str = "quick"
    version: int | None = None


@dataclass
class SkillTurn:
    """A skill to run at the start of a turn (a click, a scheduled job's step): the registry, the skill and the
    shift. ``resolved`` is the twin store's version (``services.fm_skills``); None: page 7's skill (``definition``)."""

    registry: Any
    definition: Any
    shift_date: date
    shift_label: str
    #: ``system_prompt`` dependency, called with ``skill_id`` and ``skill_context``.
    system_prompt: Callable[..., str]
    resolved: Any = None


@dataclass
class TurnRequest:
    """A turn ready to run: the conversation (reserved), its stored user message, the client and the prompt.

    A skill turn has no user message yet: the skill writes the question in the turn thread (``skill``)."""

    conversation_id: str
    user_message: Any | None
    reasoning_level: str
    user_id: str | None
    llm: Any
    tools: list[dict[str, Any]]
    system_prompt: str
    history_window: int
    resources: Mapping[str, Any]
    skill: SkillTurn | None = None
    #: Tool names the turn may use (a scheduled task's, ``services.fm_tasks``); None: every tool of the turn.
    allowed_tools: frozenset[str] | None = None
    #: Rules appended to the turn's system prompt (a scheduled task's).
    system_note: str = ""
    #: A turn that ends without a final text asks the model once more with no tools (scheduled jobs).
    answer_without_tools: bool = False
    #: Who asks (the conversation's owner), for the credits ledger.
    actor: str | None = None
    #: What the turn is about in the credits ledger: the question, or the skill's display text.
    title: str = ""


def _tool_name(tool: Mapping[str, Any]) -> str:
    function = tool.get("function")
    return str((function if isinstance(function, Mapping) else tool).get("name") or "")


@dataclass
class _Prepared:
    llm: Any
    tools: list[dict[str, Any]]
    system_prompt: str
    history_window: int
    resources: Mapping[str, Any]


def prepare(reasoning_level: str) -> _Prepared:
    """Build the client, the tool schemas and the system prompt of a turn (loads the agent stack on first use).

    Synchronous; raises ``NotConfigured`` when the stack cannot start, before anything is stored.
    """
    deps = dependencies()
    try:
        return _Prepared(
            llm=deps.llm(reasoning_level),
            tools=deps.tools(),
            system_prompt=deps.system_prompt(),
            history_window=deps.history_window(),
            resources=deps.resources(),
        )
    except Exception as exc:  # noqa: BLE001 - reported as 503 by the route
        raise NotConfigured(f"{type(exc).__name__}: {exc}") from exc


def begin_turn(
    store: TwinStore,
    conversation: Any,
    *,
    content: str,
    reasoning_level: str | None,
    user_id: str | None,
    skill: str | SkillPick | None = None,
    shift: tuple[date, str] | None = None,
    prepared: Callable[[str], _Prepared] = prepare,
) -> TurnRequest:
    """Reserve the conversation for one turn, prepare the agent and store the user message.

    Synchronous (agent start, database write): call it in a thread from async code. Raises ``Busy`` while a turn of
    the conversation runs, ``NotConfigured`` when the agent cannot start and ``UnknownSkill`` for a ``skill`` that is
    not active (nothing is stored then). With ``skill`` (a slug of ``list_skills``, or a ``SkillPick``: a library
    skill, a version) nothing is stored here: the skill runs at the start of the turn and its prompt becomes the
    question; ``shift`` (IST date, label) replaces page 7's shift for the shift skills (a scheduled job's closed
    shift). The reservation ends with the turn (``run_turn_sync``), or here when the turn cannot begin.
    """
    key = str(conversation.id)
    level = reasoning_level or conversation.reasoning_level
    # The month's credits used up: nothing is reserved or stored (inside a job's run the turn is part of started work).
    billing.check(
        "chat.skill" if skill else "chat.question",
        actor=conversation.owner,
        actor_id=user_id,
        level=level,
        detail={"conversation": key},
    )
    with _RUNNING_LOCK:
        if key in _RUNNING:
            raise Busy(key)
        _RUNNING.add(key)
    try:
        skill_turn = _skill_turn(skill, shift, store) if skill else None
        ready = prepared(level)
        row = (
            None
            if skill_turn is not None
            else store.fm.append(conversation.id, role="user", content=content, meta={"reasoning_level": level})
        )
    except BaseException:
        _release(key)
        raise
    return TurnRequest(
        conversation_id=key,
        user_message=row,
        reasoning_level=level,
        user_id=user_id,
        llm=ready.llm,
        tools=ready.tools,
        system_prompt=ready.system_prompt,
        history_window=ready.history_window,
        resources=ready.resources,
        skill=skill_turn,
        actor=conversation.owner,
        title=_title(content),
    )


def _title(text: str | None, limit: int = 120) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"


def _skill_turn(
    skill: str | SkillPick, shift: tuple[date, str] | None = None, store: TwinStore | None = None
) -> SkillTurn:
    """The skill to run, at ``shift`` (date, label) or page 7's default shift: the twin store's version
    (``services.fm_skills.resolve``) when there is a store with the skill tables, else page 7's active skill
    ``slug``."""
    from services import fm_skills

    pick = skill if isinstance(skill, SkillPick) else SkillPick(slug=skill)
    deps = dependencies()
    resolved = None
    if store is not None and fm_skills.ready(store):
        try:
            resolved = fm_skills.resolve(store, pick.collection, pick.slug, pick.version)
        except NotFound as exc:
            raise UnknownSkill(pick.slug) from exc
    elif pick.collection != "quick" or pick.version is not None:
        raise UnknownSkill(pick.slug)  # library skills and versions live in the twin store
    try:
        registry = deps.skills()
        if resolved is None:
            definitions = registry.available_skills()
        else:
            from agents.furnacemind.skill_registry import _BUILTIN_SKILLS

            definitions = list(_BUILTIN_SKILLS)
    except Exception as exc:  # noqa: BLE001 - the skill stack cannot load: reported as 503
        raise NotConfigured(f"{type(exc).__name__}: {exc}") from exc
    wanted = pick.slug.strip().lower() if resolved is None else (resolved.analysis or "")
    definition = next((d for d in definitions if d.slug == wanted), None)
    if definition is None and (resolved is None or resolved.analysis):
        raise UnknownSkill(pick.slug)
    shift_date, shift_label = shift or default_shift()
    return SkillTurn(registry, definition, shift_date, shift_label, deps.system_prompt, resolved)


def _release(conversation_id: str) -> None:
    with _RUNNING_LOCK:
        _RUNNING.discard(conversation_id)


def _shorten(text: str | None, limit: int) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"


def _question_of(message: Any) -> str:
    shown = (message.meta or {}).get("display")
    return _shorten(shown if isinstance(shown, str) and shown.strip() else message.content, QUESTION_CHARS)


def feedback_block(messages: Sequence[Any], feedback: Sequence[Any]) -> str:
    """The ratings of the conversation's answers for the next turn's system prompt: the newest
    ``FEEDBACK_IN_PROMPT``, each with the question it answered and its note (user decision 16 Dec 2026: feedback
    goes into the next answer). Empty without feedback."""
    by_seq = {m.seq: m for m in messages}
    lines = []
    for row in sorted(feedback, key=lambda f: f.seq)[-FEEDBACK_IN_PROMPT:]:
        question = by_seq.get(row.seq - 1)
        about = f'Your answer to "{_question_of(question)}"' if question is not None else "An earlier answer"
        note = _shorten(row.comment, FEEDBACK_NOTE_CHARS)
        if row.rating == "down":
            said = f': "{note}" Do not repeat this.' if note else ". Answer differently this time."
            lines.append(f"- {about} was rated needs work{said}")
        else:
            lines.append(f"- {about} was rated useful" + (f': "{note}"' if note else ". Keep what worked."))
    if not lines:
        return ""
    head = "FEEDBACK IN THIS CONVERSATION (from the person asking; take it into account in this answer)"
    return "\n".join([head, *lines])


def failed_tools_block(messages: Sequence[Any]) -> str:
    """The tools that failed in the conversation's previous answer (raised, or returned their error), for the next
    turn: after "try again" the model knows what went wrong. Empty when none failed."""
    previous = next((m for m in reversed(messages) if m.role == "assistant"), None)
    if previous is None:
        return ""
    lines = []
    for part in previous.parts or []:
        if not isinstance(part, Mapping) or part.get("type") != "tool_result":
            continue
        content = str(part.get("content") or "")
        if part.get("ok") is False or TOOL_ERROR_TEXT.match(content):
            lines.append(f"- {part.get('name') or 'a tool'}: {_shorten(content, FAILED_TOOL_CHARS)}")
    if not lines:
        return ""
    head = (
        "TOOLS THAT FAILED IN YOUR PREVIOUS ANSWER (do not call them the same way again; if the data cannot be "
        "fetched, say so)"
    )
    return "\n".join([head, *lines[-FAILED_TOOLS_IN_PROMPT:]])


def conversation_notes(store: TwinStore, conversation_id: str, *, window: int) -> str:
    """What the next turn reads about its conversation besides the replayed text: the feedback on its answers and
    the tools that failed in the previous answer."""
    try:
        messages = store.fm.messages(conversation_id, last=max(window, 2) * 2)
        feedback = store.fm.feedback(conversation_id)
    except Exception:  # noqa: BLE001 - the turn goes on without them
        log.warning("conversation notes of %s not read", conversation_id, exc_info=True)
        return ""
    return "\n\n".join(b for b in (feedback_block(messages, feedback), failed_tools_block(messages)) if b)


def turn_messages(store: TwinStore, conversation_id: str, *, system: str, window: int) -> list[dict[str, Any]]:
    """System prompt and page 7's history window over the stored messages (the new user message is the last)."""
    from agents.furnacemind.turn import history_to_messages

    # A stored message expands to at most 3 chat entries: ``window`` messages cover a window of ``window`` entries.
    history = chat_entries(store.fm.messages(conversation_id, last=max(window, 1)))
    return [{"role": "system", "content": system}, *history_to_messages(history, max_messages=window)]


class _SkillFailed(RuntimeError):
    """The quick skill raised before its question was stored."""


def start_skill(
    store: TwinStore, request: TurnRequest, state: dict[str, Any], emit: Callable[[BaseModel], None]
) -> str:
    """Run the turn's quick skill as page 7 does on a click and return the turn's system prompt.

    The skill's handler runs on the conversation's tool state (``SkillEngine`` fetches the data it pre-computes on);
    its own chart and DataFrame are then dropped (page 7's ``_queue_skill``). Its prompt is stored as the question
    (``meta``: skill, display, the context skills) and streamed as ``message.user``; the selected and the
    retrieved skill context enter the system prompt (``SkillRegistry.turn_skill_context``).
    """
    from agents.furnacemind import tool_state as tools_state
    from agents.furnacemind.turn import history_to_messages

    skill = request.skill
    assert skill is not None
    resolved = skill.resolved
    try:
        if resolved is None:
            with tools_state.bind(state):
                execution = skill.registry.execute_definition(
                    skill.definition, shift_date=skill.shift_date, shift_label=skill.shift_label
                )
        else:
            execution = _stored_skill_execution(skill, state)
        if demo.enabled():  # demo mode: the question the model reads carries no plant or supplier name
            execution = replace(
                execution,
                prompt=demo.redact_text(execution.prompt),
                display=demo.redact_text(execution.display),
                skill_context=demo.redact_text(execution.skill_context),
            )
        for key in (tools_state.FIGURE, tools_state.DATAFRAME, tools_state.DATAFRAME_META):
            state.pop(key, None)
        before = chat_entries(store.fm.messages(request.conversation_id, last=SKILL_RECENT_MESSAGES))
        context = skill.registry.turn_skill_context(
            query=execution.prompt,
            recent_messages=history_to_messages(before, max_messages=SKILL_RECENT_MESSAGES),
            selected_skill_id=execution.skill_id,
            selected_skill_context=execution.skill_context,
        )
    except Exception as exc:
        raise _SkillFailed(resolved.slug if resolved is not None else skill.definition.slug) from exc
    meta: dict[str, Any] = {
        "reasoning_level": request.reasoning_level,
        "skill": execution.skill_id,
        "display": execution.display,
    }
    if resolved is not None:
        meta.update(skill_version=resolved.version, skill_collection=resolved.collection)
    ids, slugs = list(skill.registry.last_context_skill_ids), list(skill.registry.last_context_skill_slugs)
    if ids or slugs:
        meta.update(
            exclude_from_memory=True,
            skill_context_skill_ids=ids,
            skill_context_skill_slugs=slugs,
            skill_context_source="furnacemind_skills",
        )
    row = store.fm.append(request.conversation_id, role="user", content=execution.prompt, meta=meta)
    request.title = _title(execution.display or execution.prompt)
    emit(FmUserMessageEvent(conversation_id=request.conversation_id, message=message_view(row)))
    if resolved is not None and resolved.analysis is None:  # a question skill: no numbers computed for it
        if resolved.guarded:
            from agents.furnacemind.skill_guard import skill_system_prompt

            system = skill_system_prompt(context or execution.skill_context, computed=False)
        else:
            system = request.system_prompt
    else:
        system = skill.system_prompt(skill_id=execution.skill_id, skill_context=context or execution.skill_context)
    return demo.redact_text(system) if demo.enabled() else system


def _stored_skill_execution(skill: SkillTurn, state: dict[str, Any]) -> Any:
    """The question of a twin-store skill: with an analysis, page 7's prompt with the version's note layout
    (``skill_forms.override``); without one, the version's body. Variables filled at the turn's shift."""
    from agents.furnacemind import skill_forms
    from agents.furnacemind import tool_state as tools_state
    from agents.furnacemind.skill_registry import SkillExecution
    from services import fm_skills

    resolved = skill.resolved
    values = fm_skills.values_for((skill.shift_date, skill.shift_label))
    display = resolved.display(values)
    if resolved.analysis:
        with tools_state.bind(state), skill_forms.override(resolved.render(values)):
            execution = skill.registry.execute_definition(
                skill.definition, shift_date=skill.shift_date, shift_label=skill.shift_label
            )
        return replace(execution, display=display, skill_id=resolved.slug)
    return SkillExecution(prompt=resolved.render(values), display=display, skill_id=resolved.slug)


def skill_turn_tools(skill: SkillTurn, tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The tools a skill turn is offered: page 7's skill tools (plant data only, user decision 13 Nov 2026); for a
    twin-store skill those it names (an analysis also its chart), plant data only unless it is a library question
    skill that names other tools."""
    from agents.furnacemind.skill_guard import skill_tools

    resolved = skill.resolved
    if resolved is None:
        return skill_tools(tools)
    allowed = set(resolved.tools) | ({"show_skill_chart"} if resolved.analysis else set())
    base = skill_tools(tools) if resolved.guarded else [dict(t) for t in tools]
    return [t for t in base if _tool_name(t) in allowed]


def run_turn_sync(store: TwinStore, request: TurnRequest, emit: Callable[[BaseModel], None]) -> FmMessage | None:
    """Run the turn and store the answer; every event goes to ``emit`` (called from this thread). Releases the
    conversation. Returns the stored answer, or None after an ``error`` event (the user message stays stored).
    A skill turn first runs the skill and stores its question (``start_skill``).

    The turn is one operation of the credits ledger (``chat:<conversation>:<turn>``, feature ``chat.question`` or
    ``chat.skill``); inside a scheduled job's run it is part of the run's operation. The answer's ``meta`` holds the
    operation's key and the turn's credits."""
    started = time.monotonic()
    turn_id = uuid.uuid4().hex
    key = f"chat:{request.conversation_id}:{turn_id}"
    with meter.operation(
        key,
        "chat.skill" if request.skill is not None else "chat.question",
        ref_id=request.conversation_id,
        group_id=request.conversation_id,
        actor=request.actor,
        actor_id=request.user_id,
        level=request.reasoning_level,
        detail={"href": f"/furnacemind?c={request.conversation_id}"},
        check=False,  # refused before the question was stored (``begin_turn``)
    ) as operation:
        first_call = len(operation.calls)
        try:
            return _run_turn(store, request, emit, operation, first_call, turn_id, started, own=operation.key == key)
        except Exception as exc:  # noqa: BLE001 - reported on the stream; the stored user message stays
            log.exception("FurnaceMind turn of %s failed", request.conversation_id)
            from sqlalchemy.exc import OperationalError

            # As for a 500 problem response, the exception text stays in the log.
            if isinstance(exc, _SkillFailed):
                event = FmErrorEvent(
                    status=500, title="The skill could not start", detail="Nothing was stored; see the API log."
                )
            elif isinstance(exc, OperationalError):
                event = FmErrorEvent(
                    status=503, title="The twin store is not reachable", detail="The answer was not stored."
                )
            else:
                event = FmErrorEvent(
                    status=500, title="The turn failed", detail="See the API log for this conversation."
                )
            emit(event)
            return None
        finally:
            _release(request.conversation_id)


def _run_turn(
    store: TwinStore,
    request: TurnRequest,
    emit: Callable[[BaseModel], None],
    operation: meter.Operation,
    first_call: int,
    turn_id: str,
    started: float,
    *,
    own: bool,
) -> FmMessage:
    from agents.furnacemind.turn import run_turn

    state = tool_state(request.conversation_id, user_id=request.user_id, resources=request.resources)
    system = request.system_prompt
    tools = request.tools
    if request.skill is not None:
        system = start_skill(store, request, state, emit)
        # A quick skill works on plant data only: no live-twin or optimiser tool (user decision 13 Nov 2026).
        tools = skill_turn_tools(request.skill, request.tools)
    if own and request.title:
        operation.detail["title"] = request.title
    if request.allowed_tools is not None:  # a scheduled job offers its own tools only
        tools = [dict(t) for t in tools if _tool_name(t) in request.allowed_tools]
    # A filtered list holds the only tools that may run, even when it is empty (the graph reads an empty list
    # as "every tool" otherwise).
    filtered = request.skill is not None or request.allowed_tools is not None
    # The preferences in force (the plant's and the asker's), then what the conversation's feedback and the previous
    # answer's failed tools say: every chat, skill and job turn.
    preferences = fm_preferences.prompt_block(store, person=request.actor)
    notes = conversation_notes(store, request.conversation_id, window=request.history_window)
    for block in (preferences, notes):
        if block:
            system = f"{system}\n\n{block}"
    if request.system_note:
        system = f"{system}\n\n{request.system_note}"
    messages = turn_messages(store, request.conversation_id, system=system, window=request.history_window)
    observer = _StreamObserver(emit, state)
    result = run_turn(
        llm=request.llm,
        messages=messages,
        tools=tools,
        state=state,
        observer=observer,
        turn_id=turn_id,
        answer_without_tools=request.answer_without_tools,
        allowed_tools=frozenset(_tool_name(t) for t in tools) if filtered else None,
    )
    usage_fn = getattr(request.llm, "usage_metadata", None)
    usage = _jsonable(usage_fn()) if callable(usage_fn) else {}
    meta = {
        "reasoning_level": request.reasoning_level,
        **usage,
        "tool_calls": len(result.tool_calls),
        "duration_s": round(time.monotonic() - started, 3),
        "billing_key": operation.key,
    }
    credits = billing.credits_of(operation.calls[first_call:])
    if credits is not None:
        meta["credits"] = credits
    if result.model_error:
        meta["model_error"] = meta.get("model_error") or result.model_error
    parts = [p.model_dump(mode="json") for p in observer.parts]
    parts.append(TextPart(text=result.final_text).model_dump(mode="json"))
    row = store.fm.append(
        request.conversation_id,
        role="assistant",
        content=result.final_text,
        parts=parts,
        status="failed" if result.model_error else "complete",
        model=usage.get("actual_model") or getattr(request.llm, "model", None),
        turn_id=result.turn_id,
        meta=meta,
    )
    message = message_view(row)
    emit(FmAssistantMessageEvent(conversation_id=request.conversation_id, message=message))
    return message


def start_turn(store: TwinStore, request: TurnRequest) -> AsyncIterator[str]:
    """Start the turn in the turn pool now and return its server-sent events.

    Call it from the event loop (an async route). The turn runs, is stored and releases the conversation whether or
    not the events are read: a client that goes away, even before the response starts, does not leave the
    conversation reserved. The events are the stored user message (on a skill turn once the skill has stored it),
    then the turn's events as they happen, ending with the stored answer (``message.assistant``) or an ``error``.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[BaseModel | None] = asyncio.Queue()

    def emit(event: BaseModel | None) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, event)
        except RuntimeError:  # the event loop has closed (shutdown): the turn still completes and is stored
            pass

    def work() -> None:
        try:
            run_turn_sync(store, request, emit)
        finally:
            emit(None)

    loop.run_in_executor(_pool(), work)

    async def frames() -> AsyncIterator[str]:
        if request.user_message is not None:
            yield stream_frame(
                FmUserMessageEvent(conversation_id=request.conversation_id, message=message_view(request.user_message))
            )
        while True:
            event = await queue.get()
            if event is None:
                return
            yield stream_frame(event)

    return frames()


def parse_events(body: str) -> list[dict[str, Any]]:
    """The events of a server-sent-event body as ``{"type": ..., **data}`` (tests and scripts)."""
    events: list[dict[str, Any]] = []
    for block in body.split("\n\n"):
        data = [line[len("data: ") :] for line in block.splitlines() if line.startswith("data: ")]
        if data:
            events.append(json.loads("\n".join(data)))
    return events


__all__ = [
    "Busy",
    "DatasetPart",
    "Dependencies",
    "FmConversation",
    "FmConversationSummary",
    "FmFeedback",
    "FmMessage",
    "FmSkill",
    "FmSkillList",
    "FmStreamEvent",
    "MessagePart",
    "NotConfigured",
    "PlotlyPart",
    "REASONING_LEVELS",
    "RESOURCE_RETRY_S",
    "ReasoningLevel",
    "ResourceCache",
    "SkillTurn",
    "TextPart",
    "ToolCallPart",
    "ToolResultPart",
    "TurnRequest",
    "UnknownSkill",
    "begin_turn",
    "chat_entries",
    "create_conversation",
    "dataset_csv",
    "dataset_part",
    "default_dependencies",
    "default_shift",
    "figure_part",
    "forget_states",
    "is_running",
    "list_skills",
    "load_conversation",
    "parse_events",
    "prepare",
    "recent_conversations",
    "run_turn_sync",
    "save_feedback",
    "start_skill",
    "start_turn",
    "stream_frame",
    "tool_state",
    "turn_messages",
    "use",
    "warm_up",
]
