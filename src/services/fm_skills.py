"""FurnaceMind skills with versions (user request of 12 Dec 2026; branch ``feature/fm-scheduled-tasks``).

A **skill** is FurnaceMind's basic instruction unit: a header (name, description, the text a click shows, an optional
plant **analysis**, the tools it may use) and a Markdown **body**. With an analysis (``plant_skills.SKILLS``) the
numbers, the chart and the data sections are computed in Python and the body is the note's layout
(``agents.furnacemind.skill_forms``): an edit changes the wording, never a figure. Without one the body is the question.

Two collections, one store (``twin.fm_skill`` / ``twin.fm_skill_version``):

* **quick**: the buttons above FurnaceMind's chat input, at most ``LIMITS["quick"]`` (10), in ``position`` order. They
  keep the "no IP in a skill turn" rule: plant-data tools only (``skill_guard.SKILL_TOOLS``);
* **library**: the skills scheduled jobs run (``services.fm_tasks``), at most ``LIMITS["library"]`` (20), in folders
  (one level). A job names them by slug.

Each skill has at most one **draft** (edited in place) and one **published** version, the one in use; publishing
supersedes the previous one, which stays in the history and can be restored as a new draft. Every change states the
skill's ``revision`` it started from (a later change in between: ``SkillConflict``, 409) and writes its audit row in
the same transaction (``fm.skill.create``, ``.save``, ``.publish``, ``.discard``, ``.restore``, ``.archive``,
``.unarchive``, ``.move``, ``.reorder``, ``.import``, ``.seed``). Supervisors and administrators change skills; every
signed-in user reads them, their history and their files.

Files: ``to_markdown`` / ``from_markdown`` (YAML front matter, then the body), ``template_markdown`` (a commented
blank), ``export_zip`` (a folder or a collection). In demo mode the files carry no plant or supplier name
(``utils.demo``).

The defaults (``ensure_defaults``): the seven plant skills as quick buttons and as library skills (folder *Plant
checks*), and three question skills of the library, all published as version 1 the first time a collection is read.
No Streamlit (tests/test_services_architecture.py).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import threading
import time
import uuid
import weakref
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError, ProgrammingError

from agents.furnacemind import skill_forms
from data.twin.models import FmSkill, FmSkillVersion, FmTask
from data.twin.repositories import Actor, NotFound, TwinStore
from services.fm_tools import TOOLS, ToolOption, ordered

log = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
Collection = Literal["quick", "library"]
COLLECTIONS: tuple[str, ...] = ("quick", "library")
#: Live skills a collection holds at most (user request of 12 Dec 2026).
LIMITS: dict[str, int] = {"quick": 10, "library": 20}
NAME_CHARS = 60
DESCRIPTION_CHARS = 300
BUTTON_CHARS = 120
FOLDER_CHARS = 40
NOTE_CHARS = 300
BODY_CHARS = 12_000
#: Largest skill file an upload takes (characters of text).
FILE_CHARS = 60_000
#: Folders of the library's defaults.
PLANT_CHECKS, REPORTS, TWIN = "Plant checks", "Reports", "Digital twin"
SYSTEM = Actor(name="system", role="system")
_SLUG = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_FRONT = re.compile(r"\A﻿?---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)(.*)\Z", re.S)


class SkillError(ValueError):
    """A skill that cannot be saved as given (422)."""


class SkillLimit(SkillError):
    """The collection holds its most skills already (422)."""


class SkillConflict(SkillError):
    """The change started from a revision that is no longer the skill's (409)."""


# ------------------------------------------------------------------------------------------------------ content


class SkillDoc(BaseModel):
    """What a version holds: the header and the body."""

    model_config = {"extra": "forbid"}

    name: str = Field(..., min_length=1, max_length=NAME_CHARS, description="Button and list name")
    description: str = Field("", max_length=DESCRIPTION_CHARS, description="What the skill does, one line")
    button_text: str = Field(
        "", max_length=BUTTON_CHARS, description="Text the chat shows for a click (variables filled in); empty: name"
    )
    analysis: str | None = Field(
        None, description="Plant analysis that computes the numbers (its key); null: the body is the question"
    )
    tools: list[str] = Field(default_factory=list, description="Tools the skill may use")
    body: str = Field(
        "",
        max_length=BODY_CHARS,
        description="Markdown: the question, or with an analysis the note's layout; {variables} are filled in",
    )

    @field_validator("name", "description", "button_text")
    @classmethod
    def _one_line(cls, value: str) -> str:
        return " ".join(value.split())

    @field_validator("analysis")
    @classmethod
    def _analysis(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        key = value.strip().lower()
        if key not in skill_forms.ANALYSIS_KEYS:
            raise ValueError(f"unknown analysis {value!r}: one of {', '.join(k for k, _ in skill_forms.ANALYSES)}")
        return key

    @field_validator("tools")
    @classmethod
    def _tools(cls, value: list[str]) -> list[str]:
        return ordered(value)

    @field_validator("body")
    @classmethod
    def _body(cls, value: str) -> str:
        return value.replace("\r\n", "\n").strip()


def content_hash(doc: SkillDoc) -> str:
    """SHA-256 of the version's content in canonical JSON."""
    canonical = json.dumps(doc.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _doc_of(row: FmSkillVersion) -> SkillDoc:
    return SkillDoc(
        name=row.name,
        description=row.description or "",
        button_text=row.button_text or "",
        analysis=row.analysis,
        tools=list(row.tools or []),
        body=row.body or "",
    )


def problems(collection: str, doc: SkillDoc) -> list[str]:
    """What keeps ``doc`` from being saved in ``collection`` (empty when nothing)."""
    from agents.furnacemind.skill_guard import SKILL_TOOLS, method_words_in

    found: list[str] = []
    guarded = collection == "quick" or doc.analysis is not None
    outside = [t for t in doc.tools if t not in SKILL_TOOLS]
    if guarded and outside:
        kind = "A quick button" if collection == "quick" else "A skill with a plant analysis"
        found.append(f"{kind} uses plant-data tools only; not: {', '.join(outside)}.")
    if doc.analysis is None and not doc.body:
        found.append("A skill without a plant analysis needs its question in the body.")
    words = method_words_in("\n".join((doc.name, doc.description, doc.button_text, doc.body)))
    if words:
        found.append(f"FurnaceMind skills never name a method or a model: {', '.join(words)}.")
    allowed = skill_forms.allowed_variables(doc.analysis)
    unknown = [v for v in skill_forms.variables_in(f"{doc.button_text}\n{doc.body}") if v not in allowed]
    if unknown:
        found.append(
            f"Unknown variable {', '.join('{' + v + '}' for v in unknown)}; this skill may use "
            f"{', '.join('{' + v + '}' for v in allowed)}."
        )
    return found


def _check(collection: str, doc: SkillDoc) -> None:
    found = problems(collection, doc)
    if found:
        raise SkillError(" ".join(found))


def slugify(text_: str) -> str:
    """A slug from a name: lower case, digits and ``_``, starting with a letter, at most 64 characters."""
    slug = re.sub(r"[^a-z0-9]+", "_", text_.lower()).strip("_")
    slug = re.sub(r"^[^a-z]+", "", slug)[:64].rstrip("_")
    return slug if len(slug) >= 2 else f"skill_{slug}".rstrip("_")


def _folder(value: str | None) -> str:
    clean = " ".join((value or "").replace("/", " ").replace("\\", " ").split())
    if len(clean) > FOLDER_CHARS:
        raise SkillError(f"A folder name has at most {FOLDER_CHARS} characters.")
    return clean


# --------------------------------------------------------------------------------------------------------- views


class VersionView(BaseModel):
    version: int
    status: Literal["draft", "published", "superseded"]
    name: str
    description: str
    button_text: str
    analysis: str | None
    tools: list[str]
    body: str
    content_hash: str
    change_note: str
    created_by: str
    created_at: datetime = Field(..., description="When it was written (a draft: last saved), UTC")
    published_by: str | None = None
    published_at: datetime | None = None


class VersionSummary(BaseModel):
    version: int
    status: Literal["draft", "published", "superseded"]
    name: str
    change_note: str
    created_by: str
    created_at: datetime
    published_by: str | None = None
    published_at: datetime | None = None


class SkillView(BaseModel):
    id: str
    collection: Collection
    slug: str
    folder: str
    position: int
    revision: int = Field(..., description="State every change against this number")
    archived_at: datetime | None = None
    created_by: str
    created_at: datetime
    updated_at: datetime
    published: VersionView | None = Field(None, description="The version in use; null before the first publish")
    draft: VersionView | None = Field(None, description="The version being edited")
    used_by: list[str] = Field(default_factory=list, description="Scheduled jobs that run it (library)")


class SkillList(BaseModel):
    collection: Collection
    limit: int = Field(..., description="Live skills the collection holds at most")
    skills: list[SkillView]
    archived: list[SkillView] = Field(default_factory=list, description="Archived skills, newest first")
    folders: list[str] = Field(default_factory=list, description="Folders in use (library), in order")


class SkillHistory(BaseModel):
    skill: SkillView
    versions: list[VersionSummary] = Field(..., description="Every version, newest first")


class AnalysisOption(BaseModel):
    key: str
    title: str
    variables: dict[str, str] = Field(..., description="Variables its note layout may use, with what each holds")
    default_layout: str = Field(..., description="The note layout as shipped")


class SkillOptions(BaseModel):
    analyses: list[AnalysisOption]
    variables: dict[str, str] = Field(..., description="Variables every skill may use")
    tools: list[ToolOption]
    plant_tools: list[str] = Field(..., description="Tools a quick button or a skill with an analysis may use")
    limits: dict[str, int]
    body_chars: int
    file_chars: int
    default_folders: list[str]


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def version_view(row: FmSkillVersion) -> VersionView:
    return VersionView(
        version=row.version,
        status=row.status,  # type: ignore[arg-type]
        name=row.name,
        description=row.description or "",
        button_text=row.button_text or "",
        analysis=row.analysis,
        tools=list(row.tools or []),
        body=row.body or "",
        content_hash=row.content_hash,
        change_note=row.change_note or "",
        created_by=row.created_by,
        created_at=_aware(row.created_at),  # type: ignore[arg-type]
        published_by=row.published_by,
        published_at=_aware(row.published_at),
    )


def _summary(row: FmSkillVersion) -> VersionSummary:
    return VersionSummary(
        version=row.version,
        status=row.status,  # type: ignore[arg-type]
        name=row.name,
        change_note=row.change_note or "",
        created_by=row.created_by,
        created_at=_aware(row.created_at),  # type: ignore[arg-type]
        published_by=row.published_by,
        published_at=_aware(row.published_at),
    )


def skill_view(
    row: FmSkill, current: Mapping[str, FmSkillVersion] | None = None, used_by: Sequence[str] = ()
) -> SkillView:
    now = current or {}
    return SkillView(
        id=str(row.id),
        collection=row.collection,  # type: ignore[arg-type]
        slug=row.slug,
        folder=row.folder or "",
        position=row.position or 0,
        revision=row.revision or 1,
        archived_at=_aware(row.archived_at),
        created_by=row.created_by,
        created_at=_aware(row.created_at),  # type: ignore[arg-type]
        updated_at=_aware(row.updated_at),  # type: ignore[arg-type]
        published=version_view(now["published"]) if "published" in now else None,
        draft=version_view(now["draft"]) if "draft" in now else None,
        used_by=list(used_by),
    )


def options() -> SkillOptions:
    return SkillOptions(
        analyses=[
            AnalysisOption(
                key=key,
                title=title,
                variables=skill_forms.allowed_variables(key),
                default_layout=skill_forms.FORMS[key].strip(),
            )
            for key, title in skill_forms.ANALYSES
        ],
        variables=dict(skill_forms.GENERAL),
        tools=list(TOOLS),
        plant_tools=[t.name for t in TOOLS if t.skill_turn],
        limits=dict(LIMITS),
        body_chars=BODY_CHARS,
        file_chars=FILE_CHARS,
        default_folders=[PLANT_CHECKS, REPORTS, TWIN],
    )


def jobs_using(store: TwinStore) -> dict[str, list[str]]:
    """Library slug → names of the scheduled jobs that run it."""
    out: dict[str, list[str]] = {}
    for task in store.fm_tasks.list():
        for step in task.skills or []:
            slug = str((step or {}).get("slug") or "")
            if slug:
                out.setdefault(slug, []).append(task.name)
    return out


def list_skills(store: TwinStore, collection: str) -> SkillList:
    """The collection's live skills (quick buttons in their order, the library by folder) and the archived ones."""
    _collection(collection)
    ensure_defaults(store)
    live = store.fm_skills.list(collection)
    archived = sorted(store.fm_skills.list(collection, archived=True), key=lambda r: r.archived_at, reverse=True)
    current = store.fm_skills.current([r.id for r in (*live, *archived)])
    used = jobs_using(store) if collection == "library" else {}
    folders: list[str] = []
    for row in live:
        if row.folder and row.folder not in folders:
            folders.append(row.folder)
    return SkillList(
        collection=collection,  # type: ignore[arg-type]
        limit=LIMITS[collection],
        skills=[skill_view(r, current.get(r.id), used.get(r.slug, ())) for r in live],
        archived=[skill_view(r, current.get(r.id)) for r in archived],
        folders=folders,
    )


def get_skill(store: TwinStore, skill_id: str) -> SkillView:
    row = store.fm_skills.get(skill_id)
    if row is None:
        raise NotFound(f"no FurnaceMind skill {skill_id}")
    used = jobs_using(store).get(row.slug, ()) if row.collection == "library" else ()
    return skill_view(row, store.fm_skills.current([row.id]).get(row.id), used)


def history(store: TwinStore, skill_id: str) -> SkillHistory:
    skill = get_skill(store, skill_id)
    return SkillHistory(skill=skill, versions=[_summary(v) for v in store.fm_skills.versions(skill.id)])


def version(store: TwinStore, skill_id: str, number: int) -> VersionView:
    row = store.fm_skills.version(skill_id, number) if store.fm_skills.get(skill_id) is not None else None
    if row is None:
        raise NotFound(f"no version {number} of FurnaceMind skill {skill_id}")
    return version_view(row)


def _collection(value: str) -> str:
    if value not in COLLECTIONS:
        raise SkillError(f"collection is quick or library, not {value!r}")
    return value


# ------------------------------------------------------------------------------------------------------- writes


class SkillCreate(BaseModel):
    """A new skill: its first version is a draft (published at once with ``publish``)."""

    model_config = {"extra": "forbid"}

    collection: Collection
    slug: str | None = Field(None, max_length=64, description="Fixed name; null: made from the name")
    folder: str = Field("", max_length=FOLDER_CHARS, description="Library folder")
    doc: SkillDoc
    change_note: str = Field("", max_length=NOTE_CHARS)
    publish: bool = Field(False, description="Publish the first version at once")


class DraftSave(BaseModel):
    model_config = {"extra": "forbid"}

    doc: SkillDoc
    base_revision: int = Field(..., ge=1, description="The skill's revision the edit started from")
    change_note: str = Field("", max_length=NOTE_CHARS)


class SkillChange(BaseModel):
    """A change of state (publish, discard, archive, restore an archived skill)."""

    model_config = {"extra": "forbid"}

    base_revision: int = Field(..., ge=1)
    change_note: str = Field("", max_length=NOTE_CHARS, description="Publish: the note of the version")


class SkillMove(BaseModel):
    model_config = {"extra": "forbid"}

    folder: str = Field(..., max_length=FOLDER_CHARS)
    base_revision: int = Field(..., ge=1)


class SkillOrder(BaseModel):
    model_config = {"extra": "forbid"}

    ids: list[str] = Field(..., description="The quick buttons' ids in their new order (all of them)")


class SkillCopy(BaseModel):
    model_config = {"extra": "forbid"}

    collection: Collection = Field(..., description="Collection the copy goes to")
    folder: str = Field("", max_length=FOLDER_CHARS)


class SkillImport(BaseModel):
    """A skill file uploaded as text (the browser reads the file)."""

    model_config = {"extra": "forbid"}

    text: str = Field(..., min_length=1, max_length=FILE_CHARS, description="The skill file (front matter + body)")
    collection: Collection | None = Field(None, description="Collection; null: the file's")
    folder: str | None = Field(None, max_length=FOLDER_CHARS, description="Library folder; null: the file's")


_SKILL_FIELDS = ("collection", "slug", "folder", "position", "revision", "archived_at")


def _audit_values(session: Any, row: FmSkill | None) -> dict[str, Any] | None:
    from services import audit

    if row is None:
        return None
    values = audit.row_values(row, include=_SKILL_FIELDS) or {}
    for status in ("published", "draft"):
        version_row = _current_version(session, row.id, status)
        values[status] = (
            None
            if version_row is None
            else {"version": version_row.version, "name": version_row.name, "content_hash": version_row.content_hash}
        )
    return values


def _current_version(session: Any, skill_id: uuid.UUID, status: str) -> FmSkillVersion | None:
    query = select(FmSkillVersion).where(FmSkillVersion.skill_id == skill_id, FmSkillVersion.status == status)
    return session.scalars(query).first()


def _latest_number(session: Any, skill_id: uuid.UUID) -> int:
    rows = session.scalars(select(FmSkillVersion.version).where(FmSkillVersion.skill_id == skill_id)).all()
    return max(rows, default=0)


def _lock_collection(session: Any, collection: str) -> None:
    """Serialise the writes that count a collection (PostgreSQL advisory lock; SQLite writes one at a time)."""
    if session.get_bind().dialect.name == "postgresql":
        session.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": f"twin.fm_skill:{collection}"})


def _live_count(session: Any, collection: str) -> int:
    query = select(FmSkill.id).where(FmSkill.collection == collection, FmSkill.archived_at.is_(None))
    return len(session.scalars(query).all())


def _free_slug(session: Any, collection: str, wanted: str) -> str:
    taken = set(
        session.scalars(
            select(FmSkill.slug).where(FmSkill.collection == collection, FmSkill.archived_at.is_(None))
        ).all()
    )
    if wanted not in taken:
        return wanted
    for n in range(2, 100):
        candidate = f"{wanted[:60]}_{n}"
        if candidate not in taken:
            return candidate
    raise SkillError(f"no free slug like {wanted!r}")


def _locked(session: Any, skill_id: str, base_revision: int | None = None) -> FmSkill:
    try:
        key = uuid.UUID(str(skill_id))
    except ValueError as exc:
        raise NotFound(f"no FurnaceMind skill {skill_id}") from exc
    row = session.get(FmSkill, key, with_for_update=True)
    if row is None:
        raise NotFound(f"no FurnaceMind skill {skill_id}")
    if base_revision is not None and (row.revision or 1) != base_revision:
        raise SkillConflict(
            f"the skill changed since you opened it (revision {row.revision}, you started from {base_revision}): "
            "reload it and apply your change again"
        )
    return row


def _touch(row: FmSkill, when: datetime) -> None:
    row.revision = (row.revision or 1) + 1
    row.updated_at = when


def _new_version(
    skill_id: uuid.UUID, number: int, doc: SkillDoc, actor: Actor, when: datetime, note: str, status: str = "draft"
) -> FmSkillVersion:
    row = FmSkillVersion(
        skill_id=skill_id,
        version=number,
        status=status,
        name=doc.name,
        description=doc.description,
        button_text=doc.button_text,
        analysis=doc.analysis,
        tools=list(doc.tools),
        body=doc.body,
        content_hash=content_hash(doc),
        change_note=" ".join(note.split())[:NOTE_CHARS],
        created_by=actor.name,
        created_at=when,
    )
    if status == "published":
        row.published_by, row.published_at = actor.name, when
    return row


def create_skill(store: TwinStore, actor: Actor, body: SkillCreate, *, now: datetime | None = None) -> SkillView:
    """A new skill of ``body.collection`` with version 1 (a draft, or published with ``publish``)."""
    from services import audit

    when = now or datetime.now(UTC)
    collection = _collection(body.collection)
    _check(collection, body.doc)
    ensure_defaults(store)  # a first skill never keeps a collection from its defaults
    wanted = (body.slug or "").strip().lower() or slugify(body.doc.name)
    if not _SLUG.match(wanted):
        raise SkillError("A slug is 2-64 characters: lower-case letters, digits and _, starting with a letter.")
    folder = _folder(body.folder) if collection == "library" else ""
    key = uuid.uuid4()
    with audit.admin_write(store, actor, "fm.skill.create", "fm_skill", key, at=when) as w:
        _lock_collection(w.session, collection)
        if _live_count(w.session, collection) >= LIMITS[collection]:
            label = "quick buttons" if collection == "quick" else "library skills"
            raise SkillLimit(f"At most {LIMITS[collection]} {label}: archive one first.")
        slug = _free_slug(w.session, collection, wanted)
        position = 0
        if collection == "quick":
            positions = w.session.scalars(
                select(FmSkill.position).where(FmSkill.collection == "quick", FmSkill.archived_at.is_(None))
            ).all()
            position = max(positions, default=0) + 10
        row = FmSkill(
            id=key,
            collection=collection,
            slug=slug,
            folder=folder,
            position=position,
            revision=1,
            created_by=actor.name,
            created_at=when,
            updated_at=when,
        )
        w.session.add(row)
        w.session.flush()
        w.session.add(
            _new_version(key, 1, body.doc, actor, when, body.change_note, "published" if body.publish else "draft")
        )
        w.session.flush()
        w.before = None
        w.after = _audit_values(w.session, row)
        w.details = {"name": body.doc.name, "slug": slug}
    return get_skill(store, str(key))


def save_draft(
    store: TwinStore, actor: Actor, skill_id: str, body: DraftSave, *, now: datetime | None = None
) -> SkillView:
    """Save the skill's draft (made when there is none: the next version number). A draft equal to the published
    version is not kept."""
    from services import audit

    when = now or datetime.now(UTC)
    existing = store.fm_skills.get(skill_id)
    if existing is None:
        raise NotFound(f"no FurnaceMind skill {skill_id}")
    _check(existing.collection, body.doc)
    digest = content_hash(body.doc)
    with audit.admin_write(store, actor, "fm.skill.save", "fm_skill", existing.id, at=when) as w:
        row = _locked(w.session, skill_id, body.base_revision)
        if row.archived_at is not None:
            raise SkillError("An archived skill is not edited: restore it first.")
        w.before = _audit_values(w.session, row)
        draft = _current_version(w.session, row.id, "draft")
        published = _current_version(w.session, row.id, "published")
        if published is not None and published.content_hash == digest:
            if draft is not None:  # back to the published text: the draft goes
                w.session.delete(draft)
        elif draft is not None:
            draft.name, draft.description, draft.button_text = body.doc.name, body.doc.description, body.doc.button_text
            draft.analysis, draft.tools, draft.body = body.doc.analysis, list(body.doc.tools), body.doc.body
            draft.content_hash = digest
            draft.change_note = " ".join(body.change_note.split())[:NOTE_CHARS]
            draft.created_by, draft.created_at = actor.name, when
        else:
            number = _latest_number(w.session, row.id) + 1
            w.session.add(_new_version(row.id, number, body.doc, actor, when, body.change_note))
        _touch(row, when)
        w.session.flush()
        w.after = _audit_values(w.session, row)
        w.details = {"name": body.doc.name}
    return get_skill(store, skill_id)


def publish(
    store: TwinStore, actor: Actor, skill_id: str, body: SkillChange, *, now: datetime | None = None
) -> SkillView:
    """Put the draft in use: the published version is superseded, the draft becomes the published one."""
    from services import audit

    when = now or datetime.now(UTC)
    existing = store.fm_skills.get(skill_id)
    if existing is None:
        raise NotFound(f"no FurnaceMind skill {skill_id}")
    with audit.admin_write(store, actor, "fm.skill.publish", "fm_skill", existing.id, at=when) as w:
        row = _locked(w.session, skill_id, body.base_revision)
        if row.archived_at is not None:
            raise SkillError("An archived skill is not published: restore it first.")
        draft = _current_version(w.session, row.id, "draft")
        if draft is None:
            raise SkillError("There is no draft to publish.")
        _check(row.collection, _doc_of(draft))
        w.before = _audit_values(w.session, row)
        published = _current_version(w.session, row.id, "published")
        if published is not None:
            published.status = "superseded"
            w.session.flush()  # one published version at a time (unique index)
        draft.status, draft.published_by, draft.published_at = "published", actor.name, when
        if body.change_note.strip():
            draft.change_note = " ".join(body.change_note.split())[:NOTE_CHARS]
        _touch(row, when)
        w.session.flush()
        w.after = _audit_values(w.session, row)
        w.details = {"version": draft.version, "name": draft.name}
    return get_skill(store, skill_id)


def discard_draft(
    store: TwinStore, actor: Actor, skill_id: str, body: SkillChange, *, now: datetime | None = None
) -> SkillView:
    """Drop the draft; the published version stays in use."""
    from services import audit

    when = now or datetime.now(UTC)
    existing = store.fm_skills.get(skill_id)
    if existing is None:
        raise NotFound(f"no FurnaceMind skill {skill_id}")
    with audit.admin_write(store, actor, "fm.skill.discard", "fm_skill", existing.id, at=when) as w:
        row = _locked(w.session, skill_id, body.base_revision)
        draft = _current_version(w.session, row.id, "draft")
        if draft is None:
            raise SkillError("There is no draft to discard.")
        if _current_version(w.session, row.id, "published") is None:
            raise SkillError("The skill has no published version: archive it instead.")
        w.before = _audit_values(w.session, row)
        w.session.delete(draft)
        _touch(row, when)
        w.session.flush()
        w.after = _audit_values(w.session, row)
    return get_skill(store, skill_id)


def restore(
    store: TwinStore, actor: Actor, skill_id: str, number: int, body: SkillChange, *, now: datetime | None = None
) -> SkillView:
    """Make version ``number``'s text the draft (replacing a draft there is)."""
    when = now or datetime.now(UTC)
    existing = store.fm_skills.get(skill_id)
    if existing is None:
        raise NotFound(f"no FurnaceMind skill {skill_id}")
    old = store.fm_skills.version(skill_id, number)
    if old is None:
        raise NotFound(f"no version {number} of FurnaceMind skill {skill_id}")
    doc = _doc_of(old)
    _check(existing.collection, doc)
    note = body.change_note.strip() or f"Restored from version {number}."
    return save_draft(
        store, actor, skill_id, DraftSave(doc=doc, base_revision=body.base_revision, change_note=note), now=when
    )


def archive(
    store: TwinStore, actor: Actor, skill_id: str, body: SkillChange, *, now: datetime | None = None
) -> SkillView:
    """Take the skill out of use (its slot and slug are free again); refused while a scheduled job runs it."""
    from services import audit

    when = now or datetime.now(UTC)
    existing = store.fm_skills.get(skill_id)
    if existing is None:
        raise NotFound(f"no FurnaceMind skill {skill_id}")
    if existing.collection == "library":
        jobs = jobs_using(store).get(existing.slug, [])
        if jobs:
            raise SkillError(f"Scheduled jobs run this skill: {', '.join(jobs)}. Take it out of them first.")
    with audit.admin_write(store, actor, "fm.skill.archive", "fm_skill", existing.id, at=when) as w:
        row = _locked(w.session, skill_id, body.base_revision)
        if row.archived_at is not None:
            raise SkillError("The skill is archived already.")
        w.before = _audit_values(w.session, row)
        row.archived_at = when
        _touch(row, when)
        w.session.flush()
        w.after = _audit_values(w.session, row)
    return get_skill(store, skill_id)


def unarchive(
    store: TwinStore, actor: Actor, skill_id: str, body: SkillChange, *, now: datetime | None = None
) -> SkillView:
    """Bring an archived skill back (within the collection's limit, under a slug no live skill holds)."""
    from services import audit

    when = now or datetime.now(UTC)
    existing = store.fm_skills.get(skill_id)
    if existing is None:
        raise NotFound(f"no FurnaceMind skill {skill_id}")
    with audit.admin_write(store, actor, "fm.skill.unarchive", "fm_skill", existing.id, at=when) as w:
        _lock_collection(w.session, existing.collection)
        row = _locked(w.session, skill_id, body.base_revision)
        if row.archived_at is None:
            raise SkillError("The skill is not archived.")
        if _live_count(w.session, row.collection) >= LIMITS[row.collection]:
            raise SkillLimit(f"At most {LIMITS[row.collection]} skills here: archive one first.")
        clash = w.session.scalars(
            select(FmSkill.id).where(
                FmSkill.collection == row.collection, FmSkill.slug == row.slug, FmSkill.archived_at.is_(None)
            )
        ).first()
        if clash is not None:
            raise SkillError(f"A live skill holds the slug {row.slug!r}: archive or rename that one first.")
        w.before = _audit_values(w.session, row)
        row.archived_at = None
        _touch(row, when)
        w.session.flush()
        w.after = _audit_values(w.session, row)
    return get_skill(store, skill_id)


def move(store: TwinStore, actor: Actor, skill_id: str, body: SkillMove, *, now: datetime | None = None) -> SkillView:
    """Put a library skill in another folder."""
    from services import audit

    when = now or datetime.now(UTC)
    existing = store.fm_skills.get(skill_id)
    if existing is None:
        raise NotFound(f"no FurnaceMind skill {skill_id}")
    if existing.collection != "library":
        raise SkillError("Only library skills are in folders.")
    folder = _folder(body.folder)
    with audit.admin_write(store, actor, "fm.skill.move", "fm_skill", existing.id, at=when) as w:
        row = _locked(w.session, skill_id, body.base_revision)
        w.before = _audit_values(w.session, row)
        row.folder = folder
        _touch(row, when)
        w.session.flush()
        w.after = _audit_values(w.session, row)
    return get_skill(store, skill_id)


def reorder(store: TwinStore, actor: Actor, body: SkillOrder, *, now: datetime | None = None) -> SkillList:
    """Set the order of the quick buttons (``body.ids``: every live button once)."""
    from services import audit

    when = now or datetime.now(UTC)
    with audit.admin_write(store, actor, "fm.skill.reorder", "fm_skill", "quick", at=when) as w:
        _lock_collection(w.session, "quick")
        rows = w.session.scalars(
            select(FmSkill).where(FmSkill.collection == "quick", FmSkill.archived_at.is_(None)).with_for_update()
        ).all()
        by_id = {str(r.id): r for r in rows}
        if sorted(body.ids) != sorted(by_id):
            raise SkillConflict("The quick buttons changed since you opened them: reload and order them again.")
        w.before = {"order": [r.slug for r in sorted(rows, key=lambda r: r.position)]}
        for index, key in enumerate(body.ids):
            row = by_id[key]
            if row.position != (index + 1) * 10:
                row.position = (index + 1) * 10
                _touch(row, when)
        w.session.flush()
        w.after = {"order": [by_id[k].slug for k in body.ids]}
    return list_skills(store, "quick")


def copy_to(
    store: TwinStore, actor: Actor, skill_id: str, body: SkillCopy, *, now: datetime | None = None
) -> SkillView:
    """A new skill in ``body.collection`` from this one's published version (else its draft), as a draft."""
    source = store.fm_skills.get(skill_id)
    if source is None:
        raise NotFound(f"no FurnaceMind skill {skill_id}")
    current = store.fm_skills.current([source.id]).get(source.id, {})
    text_row = current.get("published") or current.get("draft")
    if text_row is None:
        raise SkillError("The skill has no version to copy.")
    from_name = "quick buttons" if source.collection == "quick" else "the library"
    return create_skill(
        store,
        actor,
        SkillCreate(
            collection=body.collection,
            slug=source.slug,
            folder=body.folder,
            doc=_doc_of(text_row),
            change_note=f"Copied from {from_name}, version {text_row.version}.",
        ),
        now=now,
    )


# --------------------------------------------------------------------------------------------------------- files


class ParsedFile(BaseModel):
    slug: str | None
    collection: Collection | None
    folder: str | None
    doc: SkillDoc


_FILE_KEYS = {"name", "slug", "collection", "folder", "description", "button", "analysis", "tools", "version", "status"}


def to_markdown(skill: SkillView | FmSkill, row: VersionView | FmSkillVersion) -> str:
    """The skill file of one version: YAML front matter (header) and the body."""
    header: dict[str, Any] = {
        "name": row.name,
        "slug": skill.slug,
        "collection": skill.collection,
    }
    if skill.collection == "library":
        header["folder"] = skill.folder or ""
    header["description"] = row.description or ""
    header["button"] = row.button_text or ""
    header["analysis"] = row.analysis
    header["tools"] = list(row.tools or [])
    header["version"] = row.version
    header["status"] = row.status
    front = yaml.safe_dump(header, sort_keys=False, allow_unicode=True, width=10_000, default_flow_style=False)
    text_ = f"---\n{front}---\n\n{(row.body or '').strip()}\n"
    return _demo_text(text_)


def _demo_text(text_: str) -> str:
    from utils import demo

    return demo.redact_text(text_) if demo.enabled() else text_


def from_markdown(text_: str) -> ParsedFile:
    """Read a skill file (``to_markdown``'s format; ``version`` and ``status`` are ignored). ``SkillError`` with what
    is wrong."""
    if len(text_) > FILE_CHARS:
        raise SkillError(f"A skill file has at most {FILE_CHARS} characters.")
    match = _FRONT.match(text_.replace("\r\n", "\n"))
    if match is None:
        raise SkillError("A skill file starts with a header between two '---' lines (download the template).")
    try:
        header = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        raise SkillError(f"The header is not valid YAML: {exc}") from exc
    if not isinstance(header, dict):
        raise SkillError("The header holds 'key: value' lines.")
    unknown = sorted(str(k) for k in header if k not in _FILE_KEYS)
    if unknown:
        raise SkillError(f"Unknown header keys: {', '.join(unknown)} (known: {', '.join(sorted(_FILE_KEYS))}).")
    collection = header.get("collection")
    if collection is not None and collection not in COLLECTIONS:
        raise SkillError("collection is quick or library.")
    tools = header.get("tools") or []
    if isinstance(tools, str):
        tools = [t.strip() for t in tools.split(",") if t.strip()]
    try:
        doc = SkillDoc(
            name=str(header.get("name") or "").strip(),
            description=str(header.get("description") or ""),
            button_text=str(header.get("button") or ""),
            analysis=(str(header["analysis"]) if header.get("analysis") else None),
            tools=[str(t) for t in tools],
            body=match.group(2),
        )
    except ValueError as exc:
        raise SkillError(_plain_error(exc)) from exc
    slug = str(header["slug"]).strip().lower() if header.get("slug") else None
    if slug is not None and not _SLUG.match(slug):
        raise SkillError("slug is 2-64 characters: lower-case letters, digits and _, starting with a letter.")
    folder = header.get("folder")
    return ParsedFile(
        slug=slug,
        collection=collection,
        folder=None if folder is None else _folder(str(folder)),
        doc=doc,
    )


def _plain_error(exc: Exception) -> str:
    errors = getattr(exc, "errors", None)
    if callable(errors):
        parts = []
        for e in errors():
            where = ".".join(str(p) for p in e.get("loc", ()) if p != "body")
            parts.append(f"{where}: {e.get('msg')}" if where else str(e.get("msg")))
        return "; ".join(parts)
    return str(exc)


def import_file(store: TwinStore, actor: Actor, body: SkillImport, *, now: datetime | None = None) -> SkillView:
    """Upload a skill file: the draft of the live skill with its slug in the collection, else a new skill (a draft)."""
    parsed = from_markdown(body.text)
    collection = body.collection or parsed.collection or "library"
    folder = body.folder if body.folder is not None else (parsed.folder or "")
    _check(collection, parsed.doc)
    existing = store.fm_skills.by_slug(collection, parsed.slug) if parsed.slug else None
    if existing is not None:
        view = save_draft(
            store,
            actor,
            str(existing.id),
            DraftSave(doc=parsed.doc, base_revision=existing.revision or 1, change_note="Uploaded skill file."),
            now=now,
        )
        if collection == "library" and body.folder is not None and _folder(body.folder) != view.folder:
            view = move(store, actor, view.id, SkillMove(folder=body.folder, base_revision=view.revision), now=now)
        return view
    return create_skill(
        store,
        actor,
        SkillCreate(
            collection=collection,  # type: ignore[arg-type]
            slug=parsed.slug,
            folder=folder,
            doc=parsed.doc,
            change_note="Uploaded skill file.",
        ),
        now=now,
    )


def template_markdown() -> str:
    """A commented skill file to fill in (the keys, the analyses, the variables and the tools): the library's
    *Daily KPI summary* as shipped, under a new name and slug (uploading it unchanged adds a skill, it does not
    overwrite the shipped one's draft)."""
    _, folder, example = next(x for x in LIBRARY_EXTRAS if x[0] == "daily_kpi_summary")
    analyses = ", ".join(k for k, _ in skill_forms.ANALYSES)
    tools = "\n".join(f"#   {t.name}: {t.label}{'' if t.skill_turn else ' (library skills only)'}" for t in TOOLS)
    variables = "\n".join(f"#   {{{k}}}: {v}" for k, v in skill_forms.GENERAL.items())
    pulse = "\n".join(f"#   {{{k}}}: {v}" for k, v in skill_forms.ANALYSIS["shift_pulse"].items())
    listed = "\n".join(f"  - {name}" for name in example.tools)
    return f"""---
# FurnaceMind skill file. Change the values after the colons; keep the keys. Lines starting with # are notes.
name: My KPI summary
# slug: the skill's fixed name (lower-case letters, digits and _). A file with the slug of a skill updates its draft.
slug: my_kpi_summary
# collection: quick (a button above the chat) or library (a skill scheduled jobs run).
collection: library
# folder: the library folder (one level).
folder: {folder}
description: {example.description}
# button: what the chat shows for a click; variables are filled in.
button: "{example.button_text}"
# analysis: empty for a question skill, or one of: {analyses}.
#   With an analysis the numbers are computed from the plant's records and the body below is the note's layout.
analysis:
# tools: what the skill may use. A quick button or a skill with an analysis uses the plant-data tools only.
{tools}
tools:
{listed}
# The body below the header is the question (with an analysis: the note's layout). Variables it may use:
{variables}
# Shift Pulse's note layout may also use:
{pulse}
---

{example.body}
"""


def export_zip(store: TwinStore, collection: str, folder: str | None = None) -> tuple[str, bytes]:
    """``(file name, zip)`` of the collection's live skills (one folder of the library with ``folder``): each skill's
    published version, else its draft, as ``<folder>/<slug>.md``."""
    listing = list_skills(store, collection)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive_:
        for skill in listing.skills:
            if folder is not None and skill.folder != folder:
                continue
            row = skill.published or skill.draft
            if row is None:
                continue
            place = (skill.folder or "General") if collection == "library" else "quick"
            archive_.writestr(f"{_file_part(place)}/{skill.slug}.md", to_markdown(skill, row))
    name = f"furnacemind-{collection}" + (f"-{_file_part(folder)}" if folder else "") + ".zip"
    return name, buffer.getvalue()


def _file_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-") or "skills"


# --------------------------------------------------------------------------------------------------------- run

#: Seconds before a store that was not ready (not migrated, or not reachable) is asked again; ready stays ready.
READY_RECHECK_S = 60.0
_READY: weakref.WeakKeyDictionary[TwinStore, tuple[bool, float]] = weakref.WeakKeyDictionary()
_READY_LOCK = threading.Lock()


def ready(store: TwinStore) -> bool:
    """Whether ``store`` holds the skill and job tables of ``twin_0011``. A store a release has not migrated yet
    (``alembic -n twin upgrade head``) is not: the chat then shows the code's quick buttons, the skill and job routes
    answer 503 and the worker's dispatcher waits. Asked again after ``READY_RECHECK_S`` until it is."""
    now = time.monotonic()
    with _READY_LOCK:
        held = _READY.get(store)
    if held is not None and (held[0] or now - held[1] < READY_RECHECK_S):
        return held[0]
    try:
        with store.sessions() as session:
            session.execute(select(FmSkillVersion.id).limit(1)).first()
            session.execute(select(FmTask.skills).limit(1)).first()
        ok = True
    except (ProgrammingError, OperationalError) as exc:
        log.info("FurnaceMind skill and job tables not available: %s", str(exc).splitlines()[0][:200])
        ok = False
    with _READY_LOCK:
        _READY[store] = (ok, now)
    return ok


@dataclass(frozen=True)
class ResolvedSkill:
    """One version of a skill as a turn runs it."""

    skill_id: str
    collection: str
    slug: str
    version: int
    status: str
    name: str
    description: str
    button_text: str
    analysis: str | None
    tools: tuple[str, ...]
    body: str

    @property
    def guarded(self) -> bool:
        """Runs under the skill rules (plant data only, no twin routing): a quick button, an analysis, or a question
        skill whose tools are all plant-data tools."""
        from agents.furnacemind.skill_guard import SKILL_TOOLS

        return self.collection == "quick" or self.analysis is not None or set(self.tools) <= SKILL_TOOLS

    def display(self, values: Mapping[str, object]) -> str:
        return skill_forms.fill(self.button_text or self.name, values)

    def render(self, values: Mapping[str, object]) -> str:
        return skill_forms.fill(self.body, values)


def _resolved(skill: FmSkill, row: FmSkillVersion) -> ResolvedSkill:
    return ResolvedSkill(
        skill_id=str(skill.id),
        collection=skill.collection,
        slug=skill.slug,
        version=row.version,
        status=row.status,
        name=row.name,
        description=row.description or "",
        button_text=row.button_text or "",
        analysis=row.analysis,
        tools=tuple(row.tools or ()),
        body=row.body or "",
    )


def resolve(
    store: TwinStore, collection: str, slug: str, version_: int | None = None, *, draft: bool = False
) -> ResolvedSkill:
    """The live skill ``slug`` of ``collection``: its published version, version ``version_``, or its draft with
    ``draft``. ``NotFound`` when there is none."""
    ensure_defaults(store)
    skill = store.fm_skills.by_slug(collection, slug.strip().lower())
    if skill is None:
        raise NotFound(f"no live {collection} skill {slug!r}")
    if version_ is not None:
        row = store.fm_skills.version(skill.id, version_)
    else:
        row = store.fm_skills.current([skill.id]).get(skill.id, {}).get("draft" if draft else "published")
    if row is None:
        which = f"version {version_}" if version_ is not None else ("draft" if draft else "published version")
        raise NotFound(f"the skill {slug!r} has no {which}")
    return _resolved(skill, row)


def quick_buttons(store: TwinStore) -> list[ResolvedSkill]:
    """The published quick buttons in their order."""
    ensure_defaults(store)
    rows = store.fm_skills.list("quick")
    current = store.fm_skills.current([r.id for r in rows])
    return [_resolved(r, current[r.id]["published"]) for r in rows if "published" in current.get(r.id, {})]


def values_for(shift: tuple[date, str] | None, at: datetime | None = None) -> dict[str, str]:
    """The general variables at ``at`` (IST) for a skill that reads ``shift``."""
    when = (at or datetime.now(UTC)).astimezone(IST)
    values = {"date": when.date().isoformat(), "time": when.strftime("%H:%M")}
    if shift is not None:
        values.update(shift_date=str(shift[0]), shift_label=str(shift[1]))
    return values


# ------------------------------------------------------------------------------------------------------ defaults


def _code_defaults() -> list[tuple[str, SkillDoc]]:
    """The seven plant skills as the code ships them: (slug, content)."""
    from agents.furnacemind.skill_guard import SKILL_TOOLS
    from agents.furnacemind.skill_registry import _BUILTIN_SKILLS

    plant_tools = [t.name for t in TOOLS if t.name in SKILL_TOOLS and t.name != "show_skill_chart"]
    out = []
    for definition in sorted(_BUILTIN_SKILLS, key=lambda d: d.order):
        out.append(
            (
                definition.slug,
                SkillDoc(
                    name=definition.name,
                    description=definition.description,
                    button_text=definition.display_template,
                    analysis=definition.slug,
                    tools=plant_tools,
                    body=skill_forms.FORMS[definition.slug],
                ),
            )
        )
    return out


def builtin_buttons() -> list[ResolvedSkill]:
    """The quick buttons without a twin store: the code's, read-only."""
    return [
        ResolvedSkill(
            skill_id=slug,
            collection="quick",
            slug=slug,
            version=1,
            status="published",
            name=doc.name,
            description=doc.description,
            button_text=doc.button_text,
            analysis=doc.analysis,
            tools=tuple(doc.tools),
            body=doc.body,
        )
        for slug, doc in _code_defaults()
    ]


#: Question skills of the library's defaults (slug, folder, content).
LIBRARY_EXTRAS: tuple[tuple[str, str, SkillDoc], ...] = (
    (
        "handover_note",
        REPORTS,
        SkillDoc(
            name="Handover note",
            description="Turns the notes of the skills before it into a handover note for the incoming shift.",
            button_text="Handover note for the shift after {shift_label} on {shift_date}",
            tools=[],
            body=(
                "Write a handover note for the incoming shift from the notes above in this conversation (shift "
                "{shift_label} of {shift_date}): at most five bullet points, the KPIs that moved with their numbers "
                "and units, what to watch in the next 8 hours, and one action as ACTION / REASON / MAGNITUDE. Use "
                "only the numbers the notes give; say which note a number comes from when it matters."
            ),
        ),
    ),
    (
        "daily_kpi_summary",
        REPORTS,
        SkillDoc(
            name="Daily KPI summary",
            description="Fuel rate, coke rate, PCI, ETA CO and production over the last 24 hours, with a chart.",
            button_text="Daily KPI summary: {date}",
            tools=["fetch_online_data", "execute_python_plot"],
            body=(
                "Summarise the 24 hours up to {time} IST on {date} against the 24 hours before.\n\n"
                '1. Call fetch_online_data with lookback "48h", window "1 hour" and measurement_groups '
                '["process_params"].\n'
                "2. Call execute_python_plot once with code that prints, for fuel_rate, coke_rate, "
                "coal_rate_actual_value (PCI), body_etaco (ETA CO) and production_per_hour, the mean of the last 24 "
                "rows and of the 24 rows before (df.iloc[-24:] and df.iloc[-48:-24]), and assigns fig = a line chart "
                "of the five against time.\n"
                "3. Write the note: each KPI's mean with its unit (fuel, coke and PCI in kg/tHM, ETA CO in %, "
                "production in t/h) and the change against the 24 hours before, then the one KPI to watch in the "
                "next shift and why. Use only the printed numbers."
            ),
        ),
    ),
    (
        "twin_brief",
        TWIN,
        SkillDoc(
            name="Twin and plan brief",
            description="The newest digital-twin window and the newest optimiser plan against today's blend.",
            button_text="Twin and plan brief: {date} {time} IST",
            tools=["get_twin_snapshot", "get_twin_series", "get_transit", "get_optimiser_result"],
            body=(
                "Summarise the newest digital-twin window (coke burnt against modelled, shaft efficiency) and the "
                "newest optimiser plan against today's blend in six bullet points with numbers and units, and say "
                "whether the plan still fits what the furnace is doing."
            ),
        ),
    ),
)


def default_skills(collection: str) -> list[tuple[str, str, SkillDoc]]:
    """(slug, folder, content) of the skills a collection starts with."""
    plant = _code_defaults()
    if collection == "quick":
        return [(slug, "", doc) for slug, doc in plant]
    return [(slug, PLANT_CHECKS, doc) for slug, doc in plant] + list(LIBRARY_EXTRAS)


def ensure_defaults(store: TwinStore, *, now: datetime | None = None) -> list[str]:
    """Publish the default skills of each collection that has never held a skill (archived ones count), with one
    audit row per collection (``fm.skill.seed``). Idempotent; returns the collections seeded."""
    from services import audit

    seeded: list[str] = []
    for collection in COLLECTIONS:
        if store.fm_skills.held(collection):
            continue
        when = now or datetime.now(UTC)
        try:
            with audit.admin_write(store, SYSTEM, "fm.skill.seed", "fm_skill", collection, at=when) as w:
                _lock_collection(w.session, collection)
                held = w.session.scalars(select(FmSkill.id).where(FmSkill.collection == collection)).first()
                if held is not None:
                    raise _AlreadySeeded
                slugs = []
                for index, (slug, folder, doc) in enumerate(default_skills(collection), start=1):
                    skill_id = uuid.uuid4()
                    w.session.add(
                        FmSkill(
                            id=skill_id,
                            collection=collection,
                            slug=slug,
                            folder=folder,
                            position=index * 10 if collection == "quick" else 0,
                            revision=1,
                            created_by=SYSTEM.name,
                            created_at=when,
                            updated_at=when,
                        )
                    )
                    w.session.flush()
                    w.session.add(_new_version(skill_id, 1, doc, SYSTEM, when, "As shipped.", "published"))
                    slugs.append(slug)
                w.session.flush()
                w.before = None
                w.after = {"collection": collection, "skills": slugs}
            seeded.append(collection)
        except _AlreadySeeded:  # another process seeded it meanwhile
            pass
    return seeded


class _AlreadySeeded(Exception):
    """The collection holds skills already: nothing is written."""


__all__ = [
    "COLLECTIONS",
    "LIMITS",
    "DraftSave",
    "ParsedFile",
    "ResolvedSkill",
    "SkillChange",
    "SkillConflict",
    "SkillCopy",
    "SkillCreate",
    "SkillDoc",
    "SkillError",
    "SkillHistory",
    "SkillImport",
    "SkillLimit",
    "SkillList",
    "SkillMove",
    "SkillOptions",
    "SkillOrder",
    "SkillView",
    "VersionSummary",
    "VersionView",
    "archive",
    "builtin_buttons",
    "copy_to",
    "create_skill",
    "default_skills",
    "discard_draft",
    "ensure_defaults",
    "export_zip",
    "from_markdown",
    "get_skill",
    "history",
    "import_file",
    "jobs_using",
    "list_skills",
    "move",
    "options",
    "problems",
    "publish",
    "quick_buttons",
    "ready",
    "reorder",
    "resolve",
    "restore",
    "save_draft",
    "template_markdown",
    "to_markdown",
    "unarchive",
    "values_for",
    "version",
    "version_view",
]
