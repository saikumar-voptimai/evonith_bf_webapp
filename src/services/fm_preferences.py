"""FurnaceMind preferences and the AI check of a feedback note (user decisions 16 Dec 2026).

A **preference** says how a person, or the whole plant, wants the AI answers ("Give fuel and coke rates in kg/tHM,
rounded to one decimal"). It is ``personal`` (its owner's) or ``plant`` (everyone's, and the shift reports'): every
AI answer gets the block of the preferences in force (``prompt_block``): chat questions and quick skills the plant's
and the asker's, a scheduled job's run the plant's and the job owner's, an optimiser commentary the plant's and the
requester's, a shift report's narrative the plant's only. Each is at most ``TEXT_CHARS`` characters; a person has at
most ``MAX_PERSONAL`` active ones, the plant ``MAX_PLANT``; the block is at most ``BLOCK_CHARS`` characters, the
plant's first. Anyone writes, changes, turns off and deletes their own; supervisors and administrators write plant
ones and make a personal one plant-wide. Every change writes its audit row (``fm.preference.*``).

The **check of a feedback note** (``review_feedback``, the worker's ``fm.feedback_review`` after a thumbs-down note is
saved): a Fast model call decides whether the note is a general wish or about that answer only. A general one becomes
a personal preference of the note's author (``source`` feedback); the decision is stored on the feedback (``review``)
and shown under it. The check uses credits (feature ``feedback.review``); with the month's credits used up it is
skipped, and the note still goes into the conversation's next answer (``services.furnacemind.feedback_block``).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field
from sqlalchemy import func, select

from agents.llm import meter
from data.twin.models import FmPreference
from data.twin.repositories import Actor, NotFound, TwinStore, stored_review
from services import billing
from utils import demo

log = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
TEXT_CHARS = 300
MAX_PERSONAL = 20
MAX_PLANT = 30
BLOCK_CHARS = 2_500
EDITORS = ("supervisor", "admin")
#: The answer's characters the check reads.
ANSWER_CHARS = 1_500
#: The job kind of the check.
REVIEW_KIND = "fm.feedback_review"
#: A thumbs-down note is shown as being checked for this long after its save; later (worker down, a store without
#: the review column, a note saved before the check existed) it is simply used in its conversation.
REVIEW_WAIT_S = 300
THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

Scope = Literal["personal", "plant"]
Decision = Literal["conversation", "preference", "skipped", "failed"]


class PreferenceError(ValueError):
    """A preference refused: too long, empty, or over the limit."""


class NotAllowed(PermissionError):
    """The actor may not change this preference."""


# ------------------------------------------------------------------------------------------------------------ views


class PreferenceView(BaseModel):
    id: int
    scope: Scope
    owner: str | None = Field(None, description="Username of a personal preference's owner; null for the plant's")
    text: str
    active: bool
    source: Literal["feedback", "manual"]
    source_note: str = Field("", description="Where it came from, in words")
    created_by: str
    created_at: datetime
    updated_by: str
    updated_at: datetime
    editable: bool = Field(False, description="The signed-in user may change it")


class PreferenceList(BaseModel):
    personal: list[PreferenceView] = Field(description="The signed-in user's own")
    plant: list[PreferenceView] = Field(description="Everyone's (and the shift reports')")
    max_personal: int = MAX_PERSONAL
    max_plant: int = MAX_PLANT
    text_chars: int = TEXT_CHARS
    can_edit_plant: bool = Field(False, description="Supervisors and administrators")


class PreferenceSave(BaseModel):
    model_config = {"extra": "forbid"}

    text: str = Field(..., min_length=1, max_length=TEXT_CHARS)
    scope: Scope = "personal"


class PreferenceChange(BaseModel):
    model_config = {"extra": "forbid"}

    text: str | None = Field(None, min_length=1, max_length=TEXT_CHARS)
    active: bool | None = None


class FeedbackReview(BaseModel):
    """What the check decided about a thumbs-down note."""

    decision: Decision = Field(
        description="conversation: about that answer only (used in its conversation); preference: general, saved as "
        "a preference; skipped: not checked (no credits, or no model); failed: the check did not answer"
    )
    reason: str = ""
    preference_id: int | None = None
    preference_text: str | None = None
    at: datetime | None = None
    credits: float | None = Field(None, description="Credits the check used")


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _who(name: str | None) -> str | None:
    return demo.person(name) if name and demo.enabled() else name


def may_edit(row: FmPreference, actor: Actor) -> bool:
    if row.scope == "plant":
        return actor.role in EDITORS
    return row.owner == actor.name or actor.role == "admin"


def view(row: FmPreference, actor: Actor | None = None) -> PreferenceView:
    return PreferenceView(
        id=row.id,
        scope=row.scope,  # type: ignore[arg-type]
        owner=_who(row.owner),
        text=row.text,
        active=bool(row.active),
        source=row.source,  # type: ignore[arg-type]
        source_note=row.source_note or "",
        created_by=_who(row.created_by) or "",
        created_at=_aware(row.created_at),  # type: ignore[arg-type]
        updated_by=_who(row.updated_by) or "",
        updated_at=_aware(row.updated_at),  # type: ignore[arg-type]
        editable=actor is not None and may_edit(row, actor),
    )


def review_view(review: Mapping[str, Any] | None) -> FeedbackReview | None:
    if not review:
        return None
    try:
        return FeedbackReview.model_validate({k: review.get(k) for k in FeedbackReview.model_fields if k in review})
    except Exception:  # noqa: BLE001 - an unreadable review is shown as none
        return None


# ------------------------------------------------------------------------------------------------------------ reads


def _rows(store: TwinStore, *, scope: Scope, owner: str | None = None, active: bool | None = None) -> list[Any]:
    query = select(FmPreference).where(FmPreference.scope == scope)
    if scope == "personal":
        query = query.where(FmPreference.owner == owner)
    if active is not None:
        query = query.where(FmPreference.active == active)
    with store.sessions() as session:
        return list(session.scalars(query.order_by(FmPreference.created_at, FmPreference.id)))


def list_preferences(store: TwinStore, actor: Actor) -> PreferenceList:
    """The signed-in user's own preferences and the plant's."""
    return PreferenceList(
        personal=[view(r, actor) for r in _rows(store, scope="personal", owner=actor.name)],
        plant=[view(r, actor) for r in _rows(store, scope="plant")],
        can_edit_plant=actor.role in EDITORS,
    )


def in_force(store: TwinStore | None, *, person: str | None, plant: bool = True) -> tuple[list[str], list[str]]:
    """The active texts: the plant's (when ``plant``) and ``person``'s. Empty without a store or the table."""
    if store is None:
        return [], []
    try:
        plants = [r.text for r in _rows(store, scope="plant", active=True)] if plant else []
        own = [r.text for r in _rows(store, scope="personal", owner=person, active=True)] if person else []
    except Exception:  # noqa: BLE001 - a store before twin_0012, or unreachable: answers without preferences
        log.warning("FurnaceMind preferences not read", exc_info=True)
        return [], []
    return plants, own


def format_block(plants: Sequence[str], own: Sequence[str], *, whose: str = "Yours") -> str:
    """The preferences block of a system prompt, at most ``BLOCK_CHARS`` characters (the plant's first)."""
    if not plants and not own:
        return ""
    lines = ["OPERATOR PREFERENCES (follow them unless the question asks otherwise)"]
    size = len(lines[0])
    for title, texts in (("Plant-wide:", plants), (f"{whose}:", own)):
        if not texts:
            continue
        if size + len(title) + 1 > BLOCK_CHARS:
            break
        lines.append(title)
        size += len(title) + 1
        for text in texts:
            line = f"- {' '.join(text.split())}"
            if size + len(line) + 1 > BLOCK_CHARS:
                break
            lines.append(line)
            size += len(line) + 1
    return "\n".join(lines)


def prompt_block(store: TwinStore | None, *, person: str | None, plant: bool = True, whose: str = "Yours") -> str:
    """The preferences in force for an AI answer (see the module); empty when there are none."""
    plants, own = in_force(store, person=person, plant=plant)
    return format_block(plants, own, whose=whose)


# ----------------------------------------------------------------------------------------------------------- writes

FIELDS = ("scope", "owner", "text", "active", "source", "feedback_id", "source_note")


def _clean(text: str) -> str:
    clean = " ".join((text or "").split())
    if not clean:
        raise PreferenceError("a preference needs a text")
    if len(clean) > TEXT_CHARS:
        raise PreferenceError(f"a preference is at most {TEXT_CHARS} characters")
    return clean


def _count_active(session: Any, scope: Scope, owner: str | None) -> int:
    query = select(func.count()).select_from(FmPreference).where(FmPreference.scope == scope, FmPreference.active)
    if scope == "personal":
        query = query.where(FmPreference.owner == owner)
    return int(session.scalar(query) or 0)


def _check_room(session: Any, scope: Scope, owner: str | None) -> None:
    limit = MAX_PLANT if scope == "plant" else MAX_PERSONAL
    if _count_active(session, scope, owner) >= limit:
        whose = "The plant has" if scope == "plant" else "You have"
        raise PreferenceError(f"{whose} {limit} preferences in force: turn one off or delete one first")


def create(
    store: TwinStore,
    actor: Actor,
    body: PreferenceSave,
    *,
    owner_id: str | None = None,
    source: Literal["feedback", "manual"] = "manual",
    feedback_id: int | None = None,
    source_note: str = "",
    now: datetime | None = None,
) -> PreferenceView:
    """A preference of ``actor`` (personal), or of the plant (supervisors and administrators), audited
    ``fm.preference.create``."""
    from services import audit

    if body.scope == "plant" and actor.role not in EDITORS:
        raise NotAllowed("only supervisors and administrators write plant-wide preferences")
    text = _clean(body.text)
    when = now or datetime.now(UTC)
    owner = None if body.scope == "plant" else actor.name
    with audit.admin_write(store, actor, "fm.preference.create", "fm_preference", None, at=when) as w:
        _check_room(w.session, body.scope, owner)
        row = FmPreference(
            scope=body.scope,
            owner=owner,
            owner_id=owner_id if owner else None,
            text=text,
            active=True,
            source=source,
            feedback_id=feedback_id,
            source_note=source_note[:300],
            created_by=actor.name,
            created_at=when,
            updated_by=actor.name,
            updated_at=when,
        )
        w.session.add(row)
        w.session.flush()
        w.object_id = str(row.id)
        w.before = None
        w.after = audit.row_values(row, include=FIELDS)
        out = view(row, actor)
    return out


def _locked(session: Any, pref_id: int) -> FmPreference:
    row = session.get(FmPreference, pref_id, with_for_update=True)
    if row is None:
        raise NotFound(f"no preference {pref_id}")
    return row


def change(
    store: TwinStore, actor: Actor, pref_id: int, body: PreferenceChange, *, now: datetime | None = None
) -> PreferenceView:
    """Change the text, or turn it on or off (its owner, or for the plant's a supervisor or administrator), audited
    ``fm.preference.update``."""
    from services import audit

    when = now or datetime.now(UTC)
    with audit.admin_write(store, actor, "fm.preference.update", "fm_preference", pref_id, at=when) as w:
        row = _locked(w.session, pref_id)
        if not may_edit(row, actor):
            raise NotAllowed("this preference is not yours to change")
        w.before = audit.row_values(row, include=FIELDS)
        if body.text is not None:
            row.text = _clean(body.text)
        if body.active is not None and body.active != row.active:
            if body.active:
                _check_room(w.session, row.scope, row.owner)  # type: ignore[arg-type]
            row.active = body.active
        row.updated_by = actor.name
        row.updated_at = when
        w.session.flush()
        w.after = audit.row_values(row, include=FIELDS)
        out = view(row, actor)
    return out


def make_plant(store: TwinStore, actor: Actor, pref_id: int, *, now: datetime | None = None) -> PreferenceView:
    """Make a personal preference plant-wide (supervisors and administrators), audited ``fm.preference.plant``."""
    from services import audit

    if actor.role not in EDITORS:
        raise NotAllowed("only supervisors and administrators make a preference plant-wide")
    when = now or datetime.now(UTC)
    with audit.admin_write(store, actor, "fm.preference.plant", "fm_preference", pref_id, at=when) as w:
        row = _locked(w.session, pref_id)
        if row.scope == "plant":
            raise PreferenceError("the preference is plant-wide already")
        w.before = audit.row_values(row, include=FIELDS)
        if row.active:
            _check_room(w.session, "plant", None)
        row.scope, row.owner, row.owner_id = "plant", None, None
        row.updated_by = actor.name
        row.updated_at = when
        w.session.flush()
        w.after = audit.row_values(row, include=FIELDS)
        out = view(row, actor)
    return out


def delete(store: TwinStore, actor: Actor, pref_id: int, *, now: datetime | None = None) -> None:
    """Delete a preference (as ``change`` may), audited ``fm.preference.delete``."""
    from services import audit

    with audit.admin_write(store, actor, "fm.preference.delete", "fm_preference", pref_id, at=now) as w:
        row = _locked(w.session, pref_id)
        if not may_edit(row, actor):
            raise NotAllowed("this preference is not yours to delete")
        w.before = audit.row_values(row, include=FIELDS)
        w.after = None
        w.session.delete(row)


# ------------------------------------------------------------------------------------------------- feedback check

REVIEW_SYSTEM = (
    "You check an operator's note on an answer of FurnaceMind, the AI assistant of a blast furnace plant. Decide "
    "whether the note states a GENERAL wish about how answers should be written or what they should contain (units, "
    "rounding, length, format, tables or charts, which figures to give first, the language), meant for future "
    "answers too; or whether it is about THAT answer only (a wrong period or shift, a wrong figure, a missing chart "
    "for that question, a misunderstanding of the question).\n"
    "Answer with one JSON object and nothing else:\n"
    '{"general": true or false, "preference": "the wish as one short instruction to the assistant, at most 200 '
    'characters, or an empty string", "reason": "one short sentence"}'
)


class FeedbackItem(BaseModel):
    """A rated answer for the AI control page's Feedback tab."""

    conversation_id: str
    seq: int
    question: str = Field("", description="The question the answer was to (shortened)")
    rating: Literal["up", "down"]
    comment: str
    author: str
    updated_at: datetime
    review: FeedbackReview | None = None
    href: str


def _question_before(store: TwinStore, conversation_id: str, seq: int) -> tuple[str, str]:
    """The question (shortened) and the answer's text (``ANSWER_CHARS``) of answer ``seq``."""
    messages = {m.seq: m for m in store.fm.messages(conversation_id, last=None) if m.seq in (seq - 1, seq)}
    question = messages.get(seq - 1)
    answer = messages.get(seq)
    shown = (question.meta or {}).get("display") if question is not None else None
    text = shown if isinstance(shown, str) and shown.strip() else (question.content if question is not None else "")
    return " ".join((text or "").split()), (answer.content if answer is not None else "")[:ANSWER_CHARS]


def recent_feedback(store: TwinStore, *, author: str | None, limit: int = 50) -> list[FeedbackItem]:
    """The newest feedback (``author``'s, or everyone's for supervisors and administrators)."""
    items = []
    for row in store.fm.recent_feedback(author=author, limit=limit):
        question, _answer = _question_before(store, str(row.conversation_id), row.seq)
        items.append(
            FeedbackItem(
                conversation_id=str(row.conversation_id),
                seq=row.seq,
                question=question[:160],
                rating=row.rating,  # type: ignore[arg-type]
                comment=row.comment or "",
                author=_who(row.author) or "",
                updated_at=_aware(row.updated_at),  # type: ignore[arg-type]
                review=review_view(stored_review(row)),
                href=f"/furnacemind?c={row.conversation_id}",
            )
        )
    return items


def needs_review(rating: str, comment: str) -> bool:
    """Only a thumbs-down with a note is checked."""
    return rating == "down" and bool((comment or "").strip())


def parse_review(text: str) -> tuple[bool, str, str]:
    """``(general, preference, reason)`` of the model's answer; ``ValueError`` when it is not the JSON asked for."""
    clean = FENCE.sub("", THINK.sub("", text or "").strip()).strip()
    start, end = clean.find("{"), clean.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("the check's answer holds no JSON object")
    data = json.loads(clean[start : end + 1])
    if not isinstance(data, Mapping) or not isinstance(data.get("general"), bool):
        raise ValueError("the check's answer has no 'general' true or false")
    preference = " ".join(str(data.get("preference") or "").split())[:TEXT_CHARS]
    return bool(data["general"]), preference, " ".join(str(data.get("reason") or "").split())[:300]


def _review(decision: Decision, reason: str, *, checked: datetime, **extra: Any) -> dict[str, Any]:
    return {
        "decision": decision,
        "reason": reason,
        "at": datetime.now(UTC).isoformat(),
        "checked": _aware(checked).isoformat(),  # type: ignore[union-attr]
        **extra,
    }


def review_feedback(
    store: TwinStore, conversation_id: str, seq: int, *, checked: datetime | None = None, llm: Any = None
) -> FeedbackReview | None:
    """Check the thumbs-down note on answer ``seq`` (the worker's ``fm.feedback_review``): a general wish becomes a
    personal preference of its author. Stores the decision on the feedback (unless it was saved again meanwhile) and
    returns it; None when there is no note to check, or ``checked`` (the save the check was asked for) is no longer
    the feedback's last save (that save has its own check)."""
    from services import furnacemind as fm

    row = store.fm.feedback_on(conversation_id, seq)
    if row is None or not needs_review(row.rating, row.comment):
        return None
    if checked is not None and _aware(row.updated_at) != _aware(checked):
        return None
    checked = row.updated_at
    question, answer = _question_before(store, conversation_id, seq)
    key = f"feedback:{row.id}:{_aware(checked):%Y%m%dT%H%M%S%f}"  # type: ignore[str-format]
    try:
        with meter.operation(
            key,
            "feedback.review",
            ref_id=f"{conversation_id}/{seq}",
            actor=row.author,
            actor_id=row.author_id,
            level="Low",
            detail={"title": f"Feedback check: {row.comment[:80]}", "href": "/ai-control?tab=feedback"},
        ) as operation:
            client = llm if llm is not None else fm.dependencies().llm("Low")
            user = (
                f"QUESTION:\n{question[:500]}\n\nANSWER (start):\n{answer}\n\n"
                f"RATING: needs work\nOPERATOR'S NOTE:\n{row.comment}"
            )
            try:
                general, preference, reason = parse_review(client.generate(REVIEW_SYSTEM, user))
            except Exception as exc:  # noqa: BLE001 - the note still goes into the conversation
                log.warning("feedback check of %s/%s failed: %s", conversation_id, seq, exc)
                review = _review("failed", "The check did not answer; the note is used in its conversation.",
                                 checked=checked)  # fmt: skip
            else:
                review = _decide(store, row, question, general, preference, reason, checked)
            credits = billing.credits_of(list(operation.calls))
            if credits is not None:
                review["credits"] = credits
    except meter.CreditsUsedUp:
        review = _review("skipped", "Not checked: this month's credits are used up.", checked=checked)
    store.fm.set_review(conversation_id, seq, review, checked=checked)
    return review_view(review)


def _decide(
    store: TwinStore, row: Any, question: str, general: bool, preference: str, reason: str, checked: datetime
) -> dict[str, Any]:
    if not general or not preference:
        return _review("conversation", reason or "About that answer only.", checked=checked)
    day = _aware(checked).astimezone(IST)  # type: ignore[union-attr]
    note = f'From your feedback on {day:%d %b %Y}, answer to "{question[:80]}"'
    try:
        saved = create(
            store,
            Actor(row.author),
            PreferenceSave(text=preference, scope="personal"),
            owner_id=row.author_id,
            source="feedback",
            feedback_id=row.id,
            source_note=note,
        )
    except PreferenceError as exc:
        return _review("conversation", f"{reason} Not saved: {exc}.".strip(), checked=checked)
    return _review("preference", reason, checked=checked, preference_id=saved.id, preference_text=saved.text)


__all__ = [
    "BLOCK_CHARS",
    "MAX_PERSONAL",
    "MAX_PLANT",
    "REVIEW_KIND",
    "REVIEW_WAIT_S",
    "TEXT_CHARS",
    "FeedbackItem",
    "FeedbackReview",
    "NotAllowed",
    "PreferenceChange",
    "PreferenceError",
    "PreferenceList",
    "PreferenceSave",
    "PreferenceView",
    "change",
    "create",
    "delete",
    "format_block",
    "in_force",
    "list_preferences",
    "make_plant",
    "may_edit",
    "needs_review",
    "parse_review",
    "prompt_block",
    "recent_feedback",
    "review_feedback",
    "review_view",
]
