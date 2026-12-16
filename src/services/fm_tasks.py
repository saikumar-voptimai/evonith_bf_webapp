"""Scheduled FurnaceMind jobs (user requests of 11 Dec 2026; branch ``feature/fm-scheduled-tasks``; the code keeps
the name *task*, the screens say *job*).

A job sits one level above a skill. A skill is one instruction (``services.fm_skills``, the library collection:
versioned text, in folders); a job runs up to ``MAX_SKILLS`` of them in order, then its own instruction over their
notes, with the tools it allows, on the model it names, at the times it names:

* **skills**: library skills by slug, each the version published when the run starts or a pinned version;
* **instruction**: what the job asks of the skills' notes (empty with one skill: its note is the answer; empty with
  several: "combine the notes");
* **tools**: the agent's tools the job allows (``TOOLS``). A step is offered the tools its skill names that the job
  allows (a plant analysis also its chart), the composing turn the job's tools; the agent loop refuses any other
  (``agents.furnacemind.graph``);
* **model**: a reasoning profile (``reasoning_level``: Low, Medium, High = the configured OpenRouter models, shown as
  Fast, Medium and High reasoning; no view names a model id, ``services.model_names``);
* **when**: ``TaskSchedule`` in IST: set times on chosen weekdays, every 15 minutes to every day, or on request only.

A run follows ``agents.furnacemind.job_graph`` (prepare → each skill → compose → check) as FurnaceMind turns in one
conversation of the job's owner (``services.furnacemind``: the same turns as the FurnaceMind page; answer, charts and
dataset previews in ``twin.fm_message``). Each model call is tried again while the provider is busy and then once on a
fallback model (``agents.llm.resilient``; settings ``config/furnacemind_jobs.yml``); a turn that ends without text asks
once more with no tools. A step that fails does not stop the run: the run ends *partial*. ``twin.fm_task_run``
records the run: trigger, state, the conversation, the steps, the answer's first lines.

The worker runs it (job ``fm.task``, ``worker/kinds/fm_tasks.py``); its dispatcher (``dispatch``, every 30 s) takes the
slots that are due. The slots missed while the worker was down are recorded as one skipped run, and only the newest
runs, when it is no more than ``catch_up`` late; a slot that comes while the previous run still goes is skipped. A run
with no end after ``STALE`` is closed as failed.

Saves and deletes are audited (``fm.task.save``, ``fm.task.delete``). Every signed-in user reads the jobs and their
answers; a supervisor creates jobs and runs them, and changes or deletes their own (an administrator any).
No Streamlit (tests/test_services_architecture.py).
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from agents.llm import meter
from data.twin.models import FmTask, FmTaskRun
from data.twin.repositories import Actor, NotFound, TwinStore
from services import billing, model_names
from services.fm_tools import _TOOL_LABELS, DEFAULT_TOOLS, TOOL_NAMES, TOOLS, ToolOption

log = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "furnacemind_jobs.yml"
#: Job kind of a run (``services.jobs``).
JOB_KIND = "fm.task"
#: A run with no end after this long is closed as failed (the worker stopped while it ran or before it started; the
#: job ``fm.task`` stops at 30 min).
STALE = timedelta(minutes=40)
MAX_TASKS = 50
MAX_SKILLS = 5
RUNS_SHOWN = 30
SUMMARY_CHARS = 600
INSTRUCTION_CHARS = 4_000
#: Minutes an interval schedule may take: 15 minutes at least, and divisors of a day, so the slots fall on the same
#: times every day.
INTERVAL_MINUTES = (15, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720, 1440)
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
ReasoningLevel = Literal["Low", "Medium", "High"]
LEVELS: tuple[ReasoningLevel, ...] = ("Low", "Medium", "High")
RECOMMENDED_LEVEL: ReasoningLevel = "Medium"
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
#: The composing turn's question when a job of several skills has no instruction.
COMBINE = (
    "Combine the notes of this run's steps into one report: two lines on what matters most first, then one short "
    "section per note with its numbers, units and period."
)


class TaskError(ValueError):
    """A job that cannot be saved or run as given (422 / 409 by the route)."""


class TaskBusy(TaskError):
    """The job's previous run has not ended (409)."""


# ------------------------------------------------------------------------------------------------------ settings


@dataclass(frozen=True)
class JobSettings:
    """``config/furnacemind_jobs.yml``."""

    tries: int = 3
    backoff_s: tuple[float, ...] = (20.0, 60.0)
    fallback_models: tuple[str, ...] = ("Medium", "Low")
    run_budget_s: float = 1500.0
    note_chars: int = 4000
    catch_up_minutes: int = 30


@lru_cache(maxsize=1)
def job_settings() -> JobSettings:
    """The settings file, read once per process (defaults where it says nothing)."""
    try:
        with CONFIG_PATH.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    except OSError:
        raw = {}
    retry = dict(raw.get("retry") or {})
    base = JobSettings()
    return JobSettings(
        tries=int(retry.get("tries", base.tries)),
        backoff_s=tuple(float(s) for s in retry.get("backoff_s", base.backoff_s)),
        fallback_models=tuple(str(m) for m in raw.get("fallback_models", base.fallback_models) or ()),
        run_budget_s=float(raw.get("run_budget_s", base.run_budget_s)),
        note_chars=int(raw.get("note_chars", base.note_chars)),
        catch_up_minutes=int(raw.get("catch_up_minutes", base.catch_up_minutes)),
    )


# ------------------------------------------------------------------------------------------------------ schedule


class TaskSchedule(BaseModel):
    """When a job runs, in IST: ``times`` on ``days`` (0 = Monday), every ``every_minutes`` minutes from 00:``minute``,
    or ``manual`` (on request only). ``every_hours`` of an earlier schedule is read as minutes."""

    model_config = {"extra": "forbid"}

    kind: Literal["times", "interval", "manual"] = Field("times", description="times, interval or manual")
    times: list[str] = Field(default_factory=list, max_length=24, description="kind times: HH:MM in IST")
    days: list[int] = Field(default_factory=lambda: list(range(7)), description="kind times: weekdays, 0 = Monday")
    every_minutes: int | None = Field(
        None, description=f"kind interval: minutes between runs, one of {', '.join(map(str, INTERVAL_MINUTES))}"
    )
    minute: int = Field(0, ge=0, le=59, description="kind interval: first run at 00:minute IST, below every_minutes")

    @model_validator(mode="before")
    @classmethod
    def _hours(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "every_hours" in data:
            data = dict(data)
            hours = data.pop("every_hours")
            if hours is not None and data.get("every_minutes") is None:
                data["every_minutes"] = int(hours) * 60
        return data

    @field_validator("times")
    @classmethod
    def _times(cls, value: list[str]) -> list[str]:
        bad = [t for t in value if not _HHMM.match(t)]
        if bad:
            raise ValueError(f"times are HH:MM (00:00-23:59): {', '.join(bad)}")
        return sorted(set(value))

    @field_validator("days")
    @classmethod
    def _days(cls, value: list[int]) -> list[int]:
        if any(d < 0 or d > 6 for d in value):
            raise ValueError("days are 0 (Monday) to 6 (Sunday)")
        return sorted(set(value))

    @model_validator(mode="after")
    def _complete(self) -> TaskSchedule:
        if self.kind == "times" and (not self.times or not self.days):
            raise ValueError("a schedule of set times needs at least one time and one weekday")
        if self.kind == "interval":
            if self.every_minutes not in INTERVAL_MINUTES:
                raise ValueError(f"every_minutes is one of {', '.join(map(str, INTERVAL_MINUTES))} (15 at least)")
            if self.minute >= self.every_minutes:
                raise ValueError(f"the first run starts within the first interval: minute below {self.every_minutes}")
        return self


def _schedule(value: TaskSchedule | Mapping[str, Any]) -> TaskSchedule:
    return value if isinstance(value, TaskSchedule) else TaskSchedule.model_validate(value)


def _slots_of_day(schedule: TaskSchedule, day: date) -> list[datetime]:
    """The schedule's slots on one IST day, as aware IST times, in order."""
    if schedule.kind == "times":
        if day.weekday() not in schedule.days:
            return []
        minutes = [int(t[:2]) * 60 + int(t[3:]) for t in schedule.times]
    elif schedule.kind == "interval":
        minutes = list(range(schedule.minute, 1440, schedule.every_minutes or 1440))
    else:
        return []
    return [datetime(day.year, day.month, day.day, m // 60, m % 60, tzinfo=IST) for m in minutes]


def next_run(schedule: TaskSchedule | Mapping[str, Any], after: datetime) -> datetime | None:
    """The first slot strictly after ``after`` (aware), in UTC; None for a schedule on request only."""
    sched = _schedule(schedule)
    if sched.kind == "manual":
        return None
    start = after.astimezone(IST).date()
    for offset in range(8):  # a weekday comes round within a week
        for slot in _slots_of_day(sched, start + timedelta(days=offset)):
            if slot > after:
                return slot.astimezone(UTC)
    return None


def slots_between(schedule: TaskSchedule | Mapping[str, Any], start: datetime, end: datetime) -> list[datetime]:
    """The slots from ``start`` to ``end``, both included, in UTC (at most 8 days back from ``end``)."""
    sched = _schedule(schedule)
    if sched.kind == "manual" or end < start:
        return []
    first = max(start, end - timedelta(days=8))
    out: list[datetime] = []
    day = first.astimezone(IST).date()
    while day <= end.astimezone(IST).date():
        out.extend(s.astimezone(UTC) for s in _slots_of_day(sched, day) if first <= s <= end)
        day += timedelta(days=1)
    return out


def runs_per_day(schedule: TaskSchedule | Mapping[str, Any]) -> float | None:
    """Runs on an average day; None on request only."""
    sched = _schedule(schedule)
    if sched.kind == "manual":
        return None
    if sched.kind == "interval":
        return round(1440 / (sched.every_minutes or 1440), 1)
    return round(len(sched.times) * len(sched.days) / 7, 1)


def catch_up(schedule: TaskSchedule | Mapping[str, Any] | None) -> timedelta:
    """How late a slot may still run: the configured catch-up, at most the job's interval."""
    base = timedelta(minutes=job_settings().catch_up_minutes)
    try:
        sched = _schedule(schedule) if schedule is not None else None
    except ValueError:
        sched = None
    if sched is not None and sched.kind == "interval" and sched.every_minutes:
        return min(base, timedelta(minutes=sched.every_minutes))
    return base


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _span(minutes: int) -> str:
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h" if minutes % 60 == 0 else f"{minutes / 60:g} h"


def describe(schedule: TaskSchedule | Mapping[str, Any]) -> str:
    """The schedule in words, e.g. "Every day at 06:05, 14:05 and 22:05 IST", "Every 15 min (00:05, 00:20 …) IST"."""
    sched = _schedule(schedule)
    if sched.kind == "manual":
        return "On request only"
    if sched.kind == "interval":
        every = sched.every_minutes or 1440
        if every == 1440:
            return f"Every day at 00:{sched.minute:02d} IST"
        slots = [f"{m // 60:02d}:{m % 60:02d}" for m in range(sched.minute, 1440, every)]
        more = " …" if len(slots) > 3 else ""
        return f"Every {_span(every)} ({', '.join(slots[:3])}{more}) IST"
    days = sched.days
    if days == list(range(7)):
        when = "Every day"
    elif days == list(range(5)):
        when = "Mon–Fri"
    elif days == [5, 6]:
        when = "Weekends"
    else:
        when = ", ".join(WEEKDAYS[d] for d in days)
    return f"{when} at {_join(sched.times)} IST"


class SchedulePreset(BaseModel):
    id: str
    label: str
    schedule: TaskSchedule


#: Shift ends + 5 min, IST (user decision 15 Dec 2026): the handover job runs beside the shift report of HH:05 (the
#: Shift Reports page's full document with its charts and tables); ``closed_shift`` gives the shift that just ended.
SHIFT_END_TIMES = ["06:05", "14:05", "22:05"]

#: Schedules the job form offers as a start.
PRESETS: tuple[SchedulePreset, ...] = (
    SchedulePreset(id="shift_end", label="After every shift", schedule=TaskSchedule(times=SHIFT_END_TIMES)),
    SchedulePreset(id="morning", label="Every morning", schedule=TaskSchedule(times=["07:00"])),
    SchedulePreset(id="weekly", label="Weekly, Monday", schedule=TaskSchedule(times=["08:00"], days=[0])),
    SchedulePreset(id="every_15m", label="Every 15 minutes", schedule=TaskSchedule(kind="interval", every_minutes=15)),
    SchedulePreset(id="every_30m", label="Every 30 minutes", schedule=TaskSchedule(kind="interval", every_minutes=30)),
    SchedulePreset(id="every_4h", label="Every 4 hours", schedule=TaskSchedule(kind="interval", every_minutes=240)),
    SchedulePreset(id="manual", label="On request only", schedule=TaskSchedule(kind="manual")),
)


# ------------------------------------------------------------------------------------------------------- the job


class JobSkill(BaseModel):
    """One skill of a job: a library skill by slug, its published version at each run or a pinned one."""

    model_config = {"extra": "forbid"}

    slug: str = Field(..., min_length=2, max_length=64, description="Library skill (GET /api/fm/skill-files)")
    version: int | None = Field(None, ge=1, description="Pinned version; null: the version published at each run")

    @field_validator("slug")
    @classmethod
    def _slug(cls, value: str) -> str:
        return value.strip().lower()


class TaskSave(BaseModel):
    """A job as the job form saves it. ``skill`` (one slug) of an earlier form is read as ``skills``."""

    model_config = {"extra": "forbid"}

    name: str = Field(..., min_length=1, max_length=80, description="Name of the job")
    instruction: str = Field(
        "",
        max_length=INSTRUCTION_CHARS,
        description="What the job asks of its skills' notes (Markdown); may be empty when the job has skills",
    )
    skills: list[JobSkill] = Field(
        default_factory=list, max_length=MAX_SKILLS, description=f"Library skills run in order, at most {MAX_SKILLS}"
    )
    tools: list[str] = Field(default_factory=lambda: list(DEFAULT_TOOLS), description="Tools the job allows")
    schedule: TaskSchedule = Field(default_factory=lambda: TaskSchedule(kind="manual"))
    reasoning_level: ReasoningLevel = Field(
        RECOMMENDED_LEVEL, description="Model of the job's turns: a reasoning profile (GET /api/fm/tasks/options)"
    )
    enabled: bool = Field(True, description="False: the schedule is paused (a run on request still works)")

    @model_validator(mode="before")
    @classmethod
    def _one_skill(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "skill" in data:
            data = dict(data)
            slug = data.pop("skill")
            if slug and not data.get("skills"):
                data["skills"] = [{"slug": slug}]
        return data

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        clean = " ".join(value.split())
        if not clean:
            raise ValueError("a job needs a name")
        return clean

    @field_validator("tools")
    @classmethod
    def _tools(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - TOOL_NAMES)
        if unknown:
            raise ValueError(f"unknown tools: {', '.join(unknown)}")
        order = {t.name: i for i, t in enumerate(TOOLS)}
        return sorted(set(value), key=order.__getitem__)

    @field_validator("skills")
    @classmethod
    def _skills(cls, value: list[JobSkill]) -> list[JobSkill]:
        slugs = [s.slug for s in value]
        twice = sorted({s for s in slugs if slugs.count(s) > 1})
        if twice:
            raise ValueError(f"a skill runs once per job: {', '.join(twice)}")
        return value

    @model_validator(mode="after")
    def _something_to_ask(self) -> TaskSave:
        if not self.instruction.strip() and not self.skills:
            raise ValueError("a job needs an instruction, a skill, or both")
        return self


class TaskTemplate(TaskSave):
    id: str
    note: str = Field("", description="What the template is for")


def _skills(*slugs: str) -> list[JobSkill]:
    return [JobSkill(slug=s) for s in slugs]


#: Starting points of the job form (library slugs of ``fm_skills.default_skills("library")``; a test keeps them so).
TEMPLATES: tuple[TaskTemplate, ...] = (
    TaskTemplate(
        id="shift_handover",
        name="Shift handover note",
        skills=_skills("shift_pulse", "thermal_watch"),
        instruction=(
            "Turn the notes above into a handover note for the incoming shift: five bullet points at most, the KPIs "
            "that moved with their numbers, what to watch in the next 8 hours, and one action with its expected effect."
        ),
        schedule=TaskSchedule(times=SHIFT_END_TIMES),
        note="Shift Pulse and Thermal Watch 5 minutes after every shift, written as one handover note.",
    ),
    TaskTemplate(
        id="thermal_morning",
        name="Morning thermal watch",
        skills=_skills("thermal_watch"),
        schedule=TaskSchedule(times=["07:00"]),
        note="Hot-metal temperature and silicon of the last 24 h against the plant limits, every morning.",
    ),
    TaskTemplate(
        id="gas_flow_15",
        name="Gas flow every 15 minutes",
        skills=_skills("gas_flow_lens"),
        schedule=TaskSchedule(kind="interval", every_minutes=15),
        enabled=False,
        note="Wall temperatures, top gas and pressure swings every quarter hour (starts paused).",
    ),
    TaskTemplate(
        id="fuel_review",
        name="Daily fuel review",
        skills=_skills("fuel_drivers", "daily_kpi_summary"),
        instruction=(
            "List the three levers with the largest effect on tomorrow's fuel rate, each with its expected effect in "
            "kg/tHM and how sure the data are, after two lines on yesterday's KPIs."
        ),
        schedule=TaskSchedule(times=["08:00"]),
        note="Fuel Drivers and the daily KPIs every morning, ending in three levers for the day.",
    ),
    TaskTemplate(
        id="wall_heat",
        name="Wall heat and gas flow",
        skills=_skills("wall_heat_map", "gas_flow_lens"),
        instruction="Say in three lines whether the wall heat and the gas flow point to the same quadrant, and why.",
        schedule=TaskSchedule(kind="interval", every_minutes=240, minute=5),
        note="Stave heat loads and the gas flow every 4 hours, read together.",
    ),
    TaskTemplate(
        id="twin_brief",
        name="Digital twin and plan brief",
        skills=_skills("twin_brief"),
        tools=[*DEFAULT_TOOLS, "get_twin_snapshot", "get_twin_series", "get_transit", "get_optimiser_result"],
        schedule=TaskSchedule(times=["06:30"]),
        note="The twin and the optimiser's plan in one morning brief (digital-twin tools).",
    ),
    TaskTemplate(
        id="weekly_trials",
        name="Weekly trial board",
        skills=_skills("trial_board"),
        schedule=TaskSchedule(times=["09:00"], days=[0]),
        note="The open trials and what each would settle, every Monday.",
    ),
)


# ------------------------------------------------------------------------------------------------------- views


class RunStep(BaseModel):
    """One turn of a run: a skill's note or the composed answer."""

    kind: Literal["skill", "compose"]
    slug: str | None = None
    name: str
    version: int | None = None
    status: Literal["complete", "failed", "skipped"]
    duration_s: float | None = Field(None, description="Time the turn took, s")
    tool_calls: int = Field(0, description="Tool calls, count")
    figures: int = Field(0, description="Charts, count")
    retries: int = Field(0, description="Model calls tried again, count")
    fallback_used: str | None = Field(None, description="Reasoning profile that answered after the job's model failed")
    error: str | None = None
    credits: float | None = Field(None, description="Credits the step used; null: not counted")


class TaskRunView(BaseModel):
    id: int
    task_id: str
    trigger: Literal["schedule", "user"]
    requested_by: str
    scheduled_for: datetime | None = Field(None, description="The slot a scheduled run served (UTC)")
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    status: Literal["queued", "running", "complete", "partial", "failed", "skipped"]
    conversation_id: str | None = Field(None, description="FurnaceMind conversation with the answer")
    job_id: str | None = None
    summary: str = Field("", description="First lines of the answer (Markdown)")
    error: str | None = None
    duration_s: float | None = Field(None, description="Time the turns took, s")
    tool_calls: int | None = Field(None, description="Tool calls of the turns, count")
    figures: int | None = Field(None, description="Charts in the answer, count")
    datasets: int | None = Field(None, description="Dataset previews in the answer, count")
    steps: list[RunStep] = Field(default_factory=list, description="The run's turns in order")
    retries: int | None = Field(None, description="Model calls tried again, count")
    fallback_used: str | None = Field(None, description="Reasoning profile that answered after the job's model failed")
    credits: float | None = Field(None, description="Credits the run used (every step); null: not counted")
    billing_key: str | None = Field(
        None, description="The credits ledger's operation of the run (GET /api/credits/operations/{key})"
    )
    answer_seq: int | None = Field(
        None,
        description="The answer's message in the run's conversation, rated through "
        "PUT /api/fm/conversations/{conversation_id}/messages/{seq}/feedback; null: nothing to rate",
    )


class JobSkillView(JobSkill):
    name: str = Field(..., description="The skill's name (its slug when it is no longer in the library)")
    folder: str = ""
    published: int | None = Field(None, description="Version published now; null: none")
    analysis: str | None = None
    tools: list[str] = Field(default_factory=list, description="Tools the skill names")
    missing: bool = Field(False, description="Not in the library, or the pinned version does not exist")


class TaskView(BaseModel):
    id: str
    owner: str
    name: str
    instruction: str
    skills: list[JobSkillView]
    tools: list[str]
    schedule: TaskSchedule
    schedule_text: str = Field(..., description="The schedule in words")
    runs_per_day: float | None = Field(None, description="Runs on an average day; null on request only")
    reasoning_level: ReasoningLevel
    enabled: bool
    revision: int
    created_at: datetime
    updated_at: datetime
    next_run_at: datetime | None = Field(None, description="Next slot the schedule runs (UTC); null: none")
    last_run_at: datetime | None = None
    last_run: TaskRunView | None = Field(None, description="The newest run")
    credits_month: float | None = Field(
        None, description="Credits the job's runs used this month (IST calendar month); null: not counted"
    )


class ModelOption(BaseModel):
    key: ReasoningLevel
    label: str = Field(..., description="What the app calls it: Fast, Medium or High reasoning")
    recommended: bool = False


class LibrarySkillOption(BaseModel):
    slug: str
    name: str
    folder: str
    description: str
    version: int = Field(..., description="Published version")
    analysis: str | None = None
    tools: list[str]


class TaskOptions(BaseModel):
    tools: list[ToolOption]
    default_tools: list[str]
    presets: list[SchedulePreset]
    templates: list[TaskTemplate]
    models: list[ModelOption]
    fallback_models: list[str] = Field(..., description="Profiles tried after the job's model, the first other one")
    interval_minutes: list[int]
    library: list[LibrarySkillOption] = Field(..., description="Library skills with a published version")
    max_skills: int
    max_tasks: int


def model_options() -> list[ModelOption]:
    """The reasoning profiles a job can run on, by their labels (user decision 15 Dec 2026: no model id is shown)."""
    return [
        ModelOption(key=key, label=model_names.level_label(key) or key, recommended=key == RECOMMENDED_LEVEL)
        for key in LEVELS
    ]


def _profile_model(level: str) -> str | None:
    """The model id of a reasoning profile, for the run's own record (never in a view)."""
    try:
        from utils.settings import settings

        profile = (settings.llm.openrouter.reasoning_profiles or {}).get(level)
    except Exception:  # noqa: BLE001 - settings not configured
        return None
    return getattr(profile, "model_name", None)


def library_options(store: TwinStore | None) -> list[LibrarySkillOption]:
    if store is None:
        return []
    from services import fm_skills

    out = []
    for skill in fm_skills.list_skills(store, "library").skills:
        published = skill.published
        if published is None:
            continue
        out.append(
            LibrarySkillOption(
                slug=skill.slug,
                name=published.name,
                folder=skill.folder or "",
                description=published.description,
                version=published.version,
                analysis=published.analysis,
                tools=list(published.tools),
            )
        )
    return out


def options(store: TwinStore | None = None) -> TaskOptions:
    settings = job_settings()
    return TaskOptions(
        tools=list(TOOLS),
        default_tools=list(DEFAULT_TOOLS),
        presets=list(PRESETS),
        templates=list(TEMPLATES),
        models=model_options(),
        fallback_models=list(settings.fallback_models),
        interval_minutes=list(INTERVAL_MINUTES),
        library=library_options(store),
        max_skills=MAX_SKILLS,
        max_tasks=MAX_TASKS,
    )


def _step_view(stored: Mapping[str, Any]) -> RunStep:
    """A stored step (a run of before 15 Dec 2026 also holds the model that answered: left out) with its error's
    model ids hidden."""
    step = RunStep.model_validate({k: v for k, v in dict(stored).items() if k != "model"})
    step.error = model_names.hide(step.error)
    return step


def run_view(row: FmTaskRun) -> TaskRunView:
    meta = dict(row.meta or {})
    return TaskRunView(
        id=row.id,
        task_id=str(row.task_id),
        trigger=row.trigger,  # type: ignore[arg-type]
        requested_by=row.requested_by,
        scheduled_for=_aware(row.scheduled_for),
        created_at=_aware(row.created_at),  # type: ignore[arg-type]
        started_at=_aware(row.started_at),
        finished_at=_aware(row.finished_at),
        status=row.status,  # type: ignore[arg-type]
        conversation_id=str(row.conversation_id) if row.conversation_id else None,
        job_id=row.job_id,
        summary=row.summary or "",
        error=model_names.hide(row.error),
        duration_s=meta.get("duration_s"),
        tool_calls=meta.get("tool_calls"),
        figures=meta.get("figures"),
        datasets=meta.get("datasets"),
        steps=[_step_view(s) for s in meta.get("steps") or []],
        retries=meta.get("retries"),
        fallback_used=meta.get("fallback_used"),
        credits=meta.get("credits"),
        billing_key=meta.get("billing_key"),
        answer_seq=meta.get("answer_seq"),
    )


def _library_map(store: TwinStore | None) -> dict[str, LibrarySkillOption]:
    try:
        return {s.slug: s for s in library_options(store)}
    except Exception:  # noqa: BLE001 - the list still shows the jobs, by slug
        log.warning("library skills not read for the job list", exc_info=True)
        return {}


def _skill_views(row: FmTask, library: Mapping[str, LibrarySkillOption]) -> list[JobSkillView]:
    out = []
    for item in row.skills or []:
        slug = str((item or {}).get("slug") or "")
        if not slug:
            continue
        version = (item or {}).get("version")
        known = library.get(slug)
        out.append(
            JobSkillView(
                slug=slug,
                version=version,
                name=known.name if known else slug,
                folder=known.folder if known else "",
                published=known.version if known else None,
                analysis=known.analysis if known else None,
                tools=list(known.tools) if known else [],
                missing=known is None or (version is not None and version > known.version),
            )
        )
    return out


def task_view(
    row: FmTask,
    last: FmTaskRun | None = None,
    library: Mapping[str, LibrarySkillOption] | None = None,
    credits_month: float | None = None,
) -> TaskView:
    schedule = TaskSchedule.model_validate(row.schedule or {"kind": "manual"})
    return TaskView(
        id=str(row.id),
        owner=row.owner,
        name=row.name,
        instruction=row.instruction or "",
        skills=_skill_views(row, library or {}),
        tools=list(row.tools or []),
        schedule=schedule,
        schedule_text=describe(schedule) + ("" if row.enabled or schedule.kind == "manual" else " (paused)"),
        runs_per_day=runs_per_day(schedule),
        reasoning_level=row.reasoning_level,  # type: ignore[arg-type]
        enabled=row.enabled,
        revision=int(row.revision or 1),
        created_at=_aware(row.created_at),  # type: ignore[arg-type]
        updated_at=_aware(row.updated_at),  # type: ignore[arg-type]
        next_run_at=_aware(row.next_run_at),
        last_run_at=_aware(row.last_run_at),
        last_run=run_view(last) if last is not None else None,
        credits_month=credits_month,
    )


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def list_tasks(store: TwinStore) -> list[TaskView]:
    rows = store.fm_tasks.list(limit=MAX_TASKS)
    latest = store.fm_tasks.latest_runs(r.id for r in rows)
    library = _library_map(store) if rows else {}
    used = billing.group_credits(str(r.id) for r in rows) if rows else {}
    return [task_view(r, latest.get(r.id), library, _month_credits(used, r.id)) for r in rows]


def _month_credits(used: Mapping[str, float], task_id: Any) -> float | None:
    """This month's credits of a job: 0 when the ledger is on and it ran on none, None when the credits are off."""
    if billing.sink() is None:
        return None
    return used.get(str(task_id), 0.0)


def get_task(store: TwinStore, task_id: str) -> TaskView:
    row = store.fm_tasks.get(task_id)
    if row is None:
        raise NotFound(f"no FurnaceMind job {task_id}")
    latest = store.fm_tasks.latest_runs([row.id])
    used = billing.group_credits([str(row.id)])
    return task_view(row, latest.get(row.id), _library_map(store), _month_credits(used, row.id))


# ------------------------------------------------------------------------------------------------------- writes

FIELDS = (
    "owner",
    "name",
    "instruction",
    "skills",
    "tools",
    "schedule",
    "reasoning_level",
    "enabled",
    "next_run_at",
    "revision",
)


def may_change(row: FmTask, actor: Actor) -> bool:
    """The job's owner or an administrator may change or delete it."""
    return row.owner == actor.name or actor.role == "admin"


def check_skills(store: TwinStore, skills: Sequence[JobSkill]) -> None:
    """``TaskError`` unless every skill is in the library with a published version (or the pinned version)."""
    from services import fm_skills

    for item in skills:
        try:
            fm_skills.resolve(store, "library", item.slug, item.version)
        except NotFound as exc:
            if item.version:
                raise TaskError(f"the library skill {item.slug!r} has no version {item.version}") from exc
            raise TaskError(f"the library has no skill {item.slug!r} with a published version") from exc


def save_task(
    store: TwinStore,
    actor: Actor,
    body: TaskSave,
    *,
    task_id: str | None = None,
    owner_id: str | None = None,
    now: datetime | None = None,
) -> TaskView:
    """Create a job of ``actor``, or change one (its owner or an administrator; ``NotFound`` otherwise), with its
    audit row (``fm.task.save``). Each skill must be in the library (``TaskError``). The next slot is computed from
    ``now``; each save counts in ``revision``."""
    from services import audit

    when = now or datetime.now(UTC)
    check_skills(store, body.skills)
    if task_id is None:
        if len(store.fm_tasks.list(limit=MAX_TASKS + 1)) >= MAX_TASKS:
            raise TaskError(f"at most {MAX_TASKS} jobs: delete one first")
        key = uuid.uuid4()
    else:
        existing = store.fm_tasks.get(task_id)
        if existing is None or not may_change(existing, actor):
            raise NotFound(f"no FurnaceMind job {task_id} that {actor.name} may change")
        key = existing.id
    next_at = next_run(body.schedule, when) if body.enabled else None
    with audit.admin_write(store, actor, "fm.task.save", "fm_task", key, details={"name": body.name}, at=when) as w:
        row = w.session.get(FmTask, key, with_for_update=True)
        if task_id is not None and (row is None or not may_change(row, actor)):
            raise NotFound(f"no FurnaceMind job {task_id} that {actor.name} may change")
        w.before = audit.row_values(row, include=FIELDS) if row is not None else None
        if row is None:
            row = FmTask(id=key, owner=actor.name, owner_id=owner_id, created_at=when, revision=0)
            w.session.add(row)
        row.name = body.name
        row.instruction = body.instruction.strip()
        row.skills = [s.model_dump(mode="json") for s in body.skills]
        row.tools = list(body.tools)
        row.schedule = body.schedule.model_dump(mode="json")
        row.reasoning_level = body.reasoning_level
        row.enabled = body.enabled
        row.next_run_at = next_at
        row.revision = int(row.revision or 0) + 1
        row.updated_at = when
        w.session.flush()
        w.after = audit.row_values(row, include=FIELDS)
    return get_task(store, str(key))


def delete_task(store: TwinStore, actor: Actor, task_id: str, *, now: datetime | None = None) -> None:
    """Delete a job (its owner or an administrator) and its runs, with the audit row (``fm.task.delete``). The runs'
    conversations stay with their owner."""
    from services import audit

    existing = store.fm_tasks.get(task_id)
    if existing is None or not may_change(existing, actor):
        raise NotFound(f"no FurnaceMind job {task_id} that {actor.name} may change")
    with audit.admin_write(store, actor, "fm.task.delete", "fm_task", existing.id, at=now) as w:
        row = w.session.get(FmTask, existing.id, with_for_update=True)
        if row is None:
            raise NotFound(f"no FurnaceMind job {task_id}")
        w.before = audit.row_values(row, include=FIELDS)
        w.after = None
        w.session.delete(row)


def request_run(store: TwinStore, task_id: str, requested_by: str, *, now: datetime | None = None) -> FmTaskRun:
    """A run on request, queued for the worker (the caller submits its job). ``TaskBusy`` while a run of the job has
    not ended."""
    row = store.fm_tasks.get(task_id)
    if row is None:
        raise NotFound(f"no FurnaceMind job {task_id}")
    expire_stale(store, now=now)
    if store.fm_tasks.active_run(row.id) is not None:
        raise TaskBusy("the job's previous run has not ended yet")
    return store.fm_tasks.add_run(row.id, trigger="user", requested_by=requested_by, at=now)


def run_detail(store: TwinStore, run_id: int) -> tuple[TaskRunView, Any]:
    """A run and its conversation (``services.furnacemind.FmConversation``, None before the run has one)."""
    from services import furnacemind as fm

    row = store.fm_tasks.run(run_id)
    if row is None:
        raise NotFound(f"no run {run_id}")
    conversation = fm.load_conversation(store, str(row.conversation_id)) if row.conversation_id else None
    return run_view(row), conversation


# ---------------------------------------------------------------------------------------------------- dispatch


def expire_stale(store: TwinStore, *, now: datetime | None = None) -> int:
    """Close the runs that never ended (queued or running for longer than ``STALE``) as failed; how many."""
    when = now or datetime.now(UTC)
    closed = 0
    for task in store.fm_tasks.list(limit=MAX_TASKS):
        run = store.fm_tasks.active_run(task.id)
        if run is None:
            continue
        since = _aware(run.started_at or run.created_at)
        if since is not None and when - since > STALE:
            store.fm_tasks.update_run(
                run.id,
                status="failed",
                finished_at=when,
                error=f"No answer within {int(STALE.total_seconds() // 60)} min: the worker stopped or lost the job.",
            )
            closed += 1
    return closed


def _ist(at: datetime) -> str:
    return f"{at.astimezone(IST):%d %b %H:%M} IST"


def _missed(slots: list[datetime]) -> str:
    if len(slots) == 1:
        return f"Not run: the worker was not running at {_ist(slots[0])}."
    return f"{len(slots)} slots not run, {_ist(slots[0])} to {_ist(slots[-1])}: the worker was not running."


def dispatch(store: TwinStore, now: datetime | None = None) -> list[FmTaskRun]:
    """Take the due slots of every enabled job (the worker's dispatcher, every 30 s): move each job on to its next
    slot and return the runs queued for the worker (the caller submits their jobs).

    Of the slots due since the job's next slot, only the newest runs, when it is at most ``catch_up`` late; the others
    are recorded as one skipped run. A slot that comes while the job's previous run has not ended is skipped too."""
    when = now or datetime.now(UTC)
    expire_stale(store, now=when)
    queued: list[FmTaskRun] = []
    for task in store.fm_tasks.due(when):
        slot = _aware(task.next_run_at)
        assert slot is not None
        try:
            schedule: TaskSchedule | None = TaskSchedule.model_validate(task.schedule or {"kind": "manual"})
            following = next_run(schedule, when)  # type: ignore[arg-type]
        except ValueError:  # a schedule that no longer validates: stop scheduling it
            schedule, following = None, None
        if not store.fm_tasks.claim(task.id, slot, following):
            continue  # another dispatcher took it, or the job was saved meanwhile
        due = (slots_between(schedule, slot, when) if schedule is not None else []) or [slot]
        newest = due[-1]
        late = when - newest > catch_up(schedule)
        skipped = due if late else due[:-1]
        if skipped:
            reason = _missed(skipped)
            store.fm_tasks.add_run(
                task.id,
                trigger="schedule",
                requested_by="scheduler",
                scheduled_for=skipped[-1],
                status="skipped",
                error=reason,
            )
            log.info("FurnaceMind job %s: %s", task.name, reason)
        if late:
            continue
        if store.fm_tasks.active_run(task.id) is not None:
            reason = f"Not run at {_ist(newest)}: the previous run had not ended."
            store.fm_tasks.add_run(
                task.id,
                trigger="schedule",
                requested_by="scheduler",
                scheduled_for=newest,
                status="skipped",
                error=reason,
            )
            log.info("FurnaceMind job %s: %s", task.name, reason)
            continue
        queued.append(
            store.fm_tasks.add_run(task.id, trigger="schedule", requested_by="scheduler", scheduled_for=newest)
        )
    return queued


# ----------------------------------------------------------------------------------------------------- execute


@dataclass
class _Collected:
    errors: list[str]

    def __call__(self, event: Any) -> None:
        if getattr(event, "type", None) == "error":
            self.errors.append(f"{getattr(event, 'title', 'Error')}: {getattr(event, 'detail', '')}".strip(": "))


def closed_shift(at: datetime) -> tuple[date, str]:
    """The shift a job's skill reports on: the one before the shift running at ``at`` (IST date, label), so a
    handover at 14:05 reads shift A complete rather than the first 5 minutes of B. Page 7 opens on the running one."""
    from utils.shift_windows import last_completed_shift, previous_shift

    return previous_shift(*last_completed_shift(at.astimezone(IST)))


def system_note(task: FmTask, *, slot: datetime | None, tools: Iterable[str], at: datetime, feedback: str = "") -> str:
    """The rules of a job's turn, appended to the system prompt; ``feedback``: the owner's rating of the job's
    previous run (``previous_feedback``)."""
    when = f"scheduled for {_ist(slot)}" if slot is not None else f"started on request at {_ist(at)}"
    names = [_TOOL_LABELS.get(t, t) + f" ({t})" for t in tools]
    offered = ", ".join(names) if names else "none: answer from the question and the conversation only"
    note = (
        f"SCHEDULED JOB '{task.name}', {when}.\n"
        "- Nobody is reading while you work: answer completely in one message and never ask a question back.\n"
        "- Say which period your figures cover, with IST times, and give every number its unit.\n"
        f"- Tools of this turn: {offered}. No other tool is available in this turn."
    )
    return f"{note}\n\n{feedback}" if feedback else note


#: The runs looked at for the latest rated one.
FEEDBACK_RUNS = 10


def previous_feedback(store: TwinStore, task: FmTask, *, before: int) -> str:
    """The owner's rating of the job's latest rated run before run ``before`` (each run is a conversation of its
    own, so the next run reads it here), or empty."""
    try:
        for run in store.fm_tasks.runs(task.id, limit=FEEDBACK_RUNS):
            seq = (run.meta or {}).get("answer_seq")
            if run.id >= before or run.conversation_id is None or seq is None:
                continue
            row = store.fm.feedback_on(run.conversation_id, int(seq))
            if row is None:
                continue
            when = _ist(_aware(run.scheduled_for) or _aware(run.created_at))
            note = " ".join((row.comment or "").split())[:300]
            if row.rating == "down":
                said = f': "{note}" Do not repeat this.' if note else ". Answer differently this time."
                verdict = "needs work"
            else:
                said = f': "{note}"' if note else ". Keep what worked."
                verdict = "useful"
            return (
                "FEEDBACK ON THIS JOB'S PREVIOUS RUN (from its owner; take it into account in this run)\n"
                f"- The run of {when} was rated {verdict}{said}"
            )
    except Exception:  # noqa: BLE001 - the run goes on without it
        log.warning("feedback of the job %s's previous run not read", task.id, exc_info=True)
    return ""


def summary_of(text: str, limit: int = SUMMARY_CHARS) -> str:
    """The answer's first lines, cut at a word near ``limit`` characters."""
    clean = (text or "").strip()
    if len(clean) <= limit:
        return clean
    cut = clean[:limit].rsplit(" ", 1)[0].rstrip(",;:")
    return cut + " …"


def _figures(message: Any) -> tuple[int, int]:
    parts = list(getattr(message, "parts", None) or [])
    kinds = [getattr(p, "type", None) or (p.get("type") if isinstance(p, Mapping) else None) for p in parts]
    return kinds.count("plotly"), kinds.count("dataset")


class _JobRun:
    """The service's side of ``job_graph.JobHooks``: FurnaceMind turns of the job's owner in one conversation."""

    def __init__(
        self,
        store: TwinStore,
        run: FmTaskRun,
        task: FmTask,
        *,
        settings: JobSettings,
        report: Callable[[float, str], None],
        now: Callable[[], datetime],
        sleep: Callable[[float], None],
    ) -> None:
        self.store, self.run, self.task = store, run, task
        self.settings, self.report, self.sleep = settings, report, sleep
        self.t0 = time.monotonic()
        self.started = now()
        self.slot = _aware(run.scheduled_for)
        self.shift = closed_shift(self.slot or self.started)
        self.allowed = [t for t in (task.tools or []) if t in TOOL_NAMES]
        self.level = task.reasoning_level
        self.conversation_id: str | None = None
        self.total = 1
        self.done = 0
        self.feedback = previous_feedback(store, task, before=run.id)

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    # ---------------------------------------------------------------------------------------------- prepare

    def prepare(self) -> Any:
        from agents.furnacemind.job_graph import JobPlan, StepPlan
        from services import fm_skills
        from services import furnacemind as fm

        task = self.task
        steps = []
        for item in task.skills or []:
            slug = str((item or {}).get("slug") or "")
            pinned = (item or {}).get("version")
            try:
                resolved = fm_skills.resolve(self.store, "library", slug, pinned)
            except NotFound:
                which = f"version {pinned}" if pinned else "published version"
                error = f"The library has no {which} of this skill."
                steps.append(StepPlan(slug=slug, name=slug, version=None, error=error))
            else:
                steps.append(StepPlan(slug=slug, name=resolved.name, version=resolved.version))
        instruction = (task.instruction or "").strip()
        compose = bool(instruction) or len(steps) > 1
        self.total = len(steps) + (1 if compose else 0)
        model = _profile_model(self.level)
        snapshot = {
            "task": {
                "name": task.name,
                "revision": int(task.revision or 1),
                "instruction": instruction,
                "skills": [{"slug": s.slug, "version": s.version, "name": s.name} for s in steps],
                "tools": self.allowed,
                "reasoning_level": self.level,
                "model": model,
            }
        }
        if steps:
            snapshot["task"]["shift"] = f"{self.shift[0].isoformat()} {self.shift[1]}"
        title = f"Job: {task.name} · {_ist(self.slot or self.started)}"
        conversation = fm.create_conversation(
            self.store, owner=task.owner, owner_id=task.owner_id, reasoning_level=self.level, title=title
        )
        self.conversation_id = conversation.id
        self.store.fm_tasks.update_run(
            self.run.id,
            status="running",
            started_at=self.started,
            conversation_id=uuid.UUID(conversation.id),
            meta=snapshot,
        )
        return JobPlan(steps=steps, compose=compose)

    # ------------------------------------------------------------------------------------------------- turns

    def _client(self, primary: Any, fraction: float) -> Any:
        from agents.llm.resilient import ResilientChat
        from services import furnacemind as fm

        level = next((m for m in self.settings.fallback_models if m != self.level and m in LEVELS), None)
        return ResilientChat(
            primary,
            fallback=(lambda: fm.dependencies().llm(level)) if level else None,
            fallback_label=level,
            tries=self.settings.tries,
            backoff_s=self.settings.backoff_s,
            sleep=self.sleep,
            on_event=lambda kind, text: self.report(fraction, text[:1].upper() + text[1:]),
        )

    def _turn(self, *, content: str, skill: Any, note: str, label: str) -> Any:
        from agents.furnacemind.job_graph import StepOutcome
        from services import furnacemind as fm

        fraction = 0.1 + 0.8 * self.done / max(self.total, 1)
        self.done += 1
        self.report(fraction, label)
        started = time.monotonic()
        row = self.store.fm.get(self.conversation_id)
        request = fm.begin_turn(
            self.store,
            row,
            content=content,
            reasoning_level=self.level,
            user_id=self.task.owner_id,
            skill=skill,
            shift=self.shift if skill is not None else None,
        )
        offered = frozenset([*self.allowed, "show_skill_chart"] if skill is not None else self.allowed)
        request.allowed_tools = offered
        request.system_note = note
        request.answer_without_tools = True
        client = self._client(request.llm, fraction)
        request.llm = client
        errors: list[str] = []
        operation = meter.current()
        first_call = len(operation.calls) if operation is not None else 0
        with meter.step(label):
            message = fm.run_turn_sync(self.store, request, _Collected(errors))
        common = {
            "duration_s": round(time.monotonic() - started, 1),
            "retries": client.retries,
            "fallback_used": client.fallback_used,
            "credits": billing.credits_of(operation.calls[first_call:]) if operation is not None else None,
        }
        if message is None:
            return StepOutcome(status="failed", error="; ".join(errors) or "The turn stored no answer.", **common)
        figures, datasets = _figures(message)
        common.update(
            tool_calls=int((message.meta or {}).get("tool_calls") or 0),
            figures=figures,
            datasets=datasets,
            seq=message.seq,
        )
        if message.status == "failed":
            tried = f"{self.settings.tries} tries" + (
                f" and the {model_names.level_label(client.fallback_used)} profile" if client.fallback_used else ""
            )
            last = client.failures[-1] if client.failures else (message.meta or {}).get("model_error") or ""
            return StepOutcome(
                status="failed", error=f"The model did not answer after {tried}. {last}".strip(), **common
            )
        if not (message.content or "").strip():
            return StepOutcome(status="failed", error="The model gave an empty answer.", **common)
        return StepOutcome(status="complete", text=message.content, **common)

    def run_skill(self, index: int, step: Any, total: int) -> Any:
        from services import furnacemind as fm

        note = system_note(
            self.task,
            slot=self.slot,
            tools=sorted({*self.allowed, "show_skill_chart"}),
            at=self.started,
            feedback=self.feedback,
        )
        then = (
            "This note is the job's answer."
            if index + 1 == self.total
            else "Write this skill's note only; the job's later steps use it."
        )
        note += f"\n- Step {index + 1} of {total}: the skill '{step.name}' (version {step.version}). {then}"
        pick = fm.SkillPick(slug=step.slug, collection="library", version=step.version)
        return self._turn(content="", skill=pick, note=note, label=f"Step {index + 1} of {total}: {step.name}")

    def run_compose(self, notes: Sequence[tuple[str, str]]) -> Any:
        instruction = (self.task.instruction or "").strip() or COMBINE
        note = system_note(self.task, slot=self.slot, tools=self.allowed, at=self.started, feedback=self.feedback)
        if notes:
            body = "\n\n".join(f"### {name}\n{text}" for name, text in notes)
            note += (
                "\n- Final step: answer the job's instruction from the notes of this run's steps below; do not fetch "
                f"again what a note already gives.\n\nNOTES OF THIS RUN'S STEPS:\n{body}"
            )
        elif self.task.skills:
            note += "\n- Final step: no step of this run gave a note; answer from what the tools give and say so."
        return self._turn(content=instruction, skill=None, note=note, label="Composing the answer")


def execute_run(
    store: TwinStore,
    run_id: int,
    *,
    progress: Callable[[float, str], None] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    settings: JobSettings | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> TaskRunView:
    """Run a queued run (in the worker's thread) through ``job_graph.run_job``: each skill's turn, then the composing
    turn, with the job's tools only, retries and the fallback model; then the run's state, steps and summary.

    The run is one operation of the credits ledger (``fmrun:<run>``, feature ``job.run``, grouped by the job); its
    turns are its steps. When the month's credits are used up the run does not start: a scheduled slot is recorded
    as skipped, a run on request as failed, with the message."""
    report = progress or (lambda fraction, message: None)
    run = store.fm_tasks.run(run_id)
    if run is None:
        raise NotFound(f"no run {run_id}")
    task = store.fm_tasks.get(run.task_id)
    if task is None:
        raise NotFound(f"the job of run {run_id} was deleted")
    if run.status not in ("queued", "running"):
        return run_view(run)
    config = settings or job_settings()
    key = f"fmrun:{run.id}"
    try:
        with meter.operation(
            key,
            "job.run",
            ref_id=str(run.id),
            group_id=str(task.id),
            actor=task.owner,
            actor_id=task.owner_id,
            level=task.reasoning_level,
            detail={"title": f"Job: {task.name}", "href": f"/furnacemind/tasks?task={task.id}&run={run.id}"},
        ) as operation:
            return _execute(store, run, task, config, report, now, sleep, operation)
    except meter.CreditsUsedUp as exc:
        when = now()
        if run.trigger == "schedule":
            slot = _aware(run.scheduled_for) or when
            error = f"Not run at {_ist(slot)}: {exc}"
        else:
            error = str(exc)
        final = store.fm_tasks.update_run(
            run.id, status="skipped" if run.trigger == "schedule" else "failed", finished_at=when, error=error
        )
        log.info("FurnaceMind job %s, run %s: %s", task.name, run.id, error)
        report(1.0, "Credits used up")
        assert final is not None
        return run_view(final)


def _execute(
    store: TwinStore,
    run: FmTaskRun,
    task: FmTask,
    config: JobSettings,
    report: Callable[[float, str], None],
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
    operation: meter.Operation,
) -> TaskRunView:
    from agents.furnacemind.job_graph import run_job

    hooks = _JobRun(store, run, task, settings=config, report=report, now=now, sleep=sleep)
    billed = {"billing_key": operation.key}
    try:
        result = run_job(hooks, budget_s=config.run_budget_s, note_chars=config.note_chars)
    except Exception as exc:  # noqa: BLE001 - the run records the failure; the worker log has the trace
        log.exception("FurnaceMind job %s, run %s failed", task.name, run.id)
        final = store.fm_tasks.update_run(
            run.id,
            status="failed",
            finished_at=now(),
            error=f"{type(exc).__name__}: {exc}"[:2000],
            meta={"duration_s": round(hooks.elapsed(), 1), **billed, **_credits(operation)},
        )
        report(1.0, "Failed")
        assert final is not None
        return run_view(final)
    steps = [
        RunStep(
            kind="skill",
            slug=plan.slug,
            name=plan.name,
            version=plan.version,
            status=outcome.status,
            duration_s=outcome.duration_s or None,
            tool_calls=outcome.tool_calls,
            figures=outcome.figures,
            retries=outcome.retries,
            fallback_used=outcome.fallback_used,
            error=outcome.error,
            credits=outcome.credits,
        )
        for plan, outcome in result.steps
    ]
    if result.compose is not None:
        c = result.compose
        steps.append(
            RunStep(
                kind="compose",
                name="Answer" if (task.instruction or "").strip() else "Combined notes",
                status=c.status,
                duration_s=c.duration_s or None,
                tool_calls=c.tool_calls,
                figures=c.figures,
                retries=c.retries,
                fallback_used=c.fallback_used,
                error=c.error,
                credits=c.credits,
            )
        )
    outcomes = [o for _p, o in result.steps] + ([result.compose] if result.compose is not None else [])
    fallbacks = [o.fallback_used for o in outcomes if o.fallback_used]
    meta = {
        "duration_s": round(hooks.elapsed(), 1),
        "tool_calls": sum(o.tool_calls for o in outcomes),
        "figures": sum(o.figures for o in outcomes),
        "datasets": sum(o.datasets for o in outcomes),
        "steps": [s.model_dump(mode="json") for s in steps],
        "retries": sum(o.retries for o in outcomes),
        "fallback_used": fallbacks[-1] if fallbacks else None,
        "answer_seq": answer_seq(result),
        **billed,
        **_credits(operation),
    }
    final = store.fm_tasks.update_run(
        run.id,
        status=result.status,
        finished_at=now(),
        summary=summary_of(result.answer),
        error="; ".join(result.errors)[:2000] or None,
        meta=meta,
    )
    report(1.0, "Done" if result.status == "complete" else result.status.capitalize())
    assert final is not None
    return run_view(final)


def answer_seq(result: Any) -> int | None:
    """The message the owner rates as the run's answer: the composing turn's, else the one skill's note, else the
    last step that answered (the notes joined have no message of their own)."""
    if result.compose is not None and result.compose.status == "complete":
        return result.compose.seq
    answered = [o for _p, o in result.steps if o.status == "complete" and o.seq is not None]
    return answered[-1].seq if answered and result.status != "failed" else None


def _credits(operation: meter.Operation) -> dict[str, float]:
    """``{"credits": ...}`` of the run's calls so far, or nothing when the credits are off."""
    credits = billing.credits_of(list(operation.calls))
    return {} if credits is None else {"credits": credits}


__all__ = [
    "COMBINE",
    "DEFAULT_TOOLS",
    "INTERVAL_MINUTES",
    "JOB_KIND",
    "MAX_SKILLS",
    "PRESETS",
    "STALE",
    "TEMPLATES",
    "TOOLS",
    "TOOL_NAMES",
    "JobSettings",
    "JobSkill",
    "JobSkillView",
    "RunStep",
    "TaskBusy",
    "TaskError",
    "TaskOptions",
    "TaskRunView",
    "TaskSave",
    "TaskSchedule",
    "TaskTemplate",
    "TaskView",
    "catch_up",
    "check_skills",
    "delete_task",
    "describe",
    "dispatch",
    "execute_run",
    "expire_stale",
    "get_task",
    "job_settings",
    "list_tasks",
    "next_run",
    "options",
    "request_run",
    "run_detail",
    "run_view",
    "runs_per_day",
    "save_task",
    "slots_between",
    "summary_of",
    "system_note",
    "task_view",
]
