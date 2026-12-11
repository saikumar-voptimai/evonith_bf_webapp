"""Scheduled FurnaceMind tasks (user request of 11 Dec 2026, for the demo first; branch ``feature/fm-scheduled-tasks``).

A task asks FurnaceMind's agent something on a schedule and keeps the answers:

* **what**: an instruction (a question in the user's words), a quick skill (``GET /api/fm/skills``: the skill computes
  its numbers from the plant's records and the model writes the note), or both: the skill first, then the instruction
  as the follow-up in the same conversation;
* **tools**: the agent's tools the task may use (``TOOLS``, grouped as the run form shows them). The turn is offered
  those only, and the agent loop refuses any other (``agents.furnacemind.graph``). A skill turn also keeps its own
  rule: plant-data tools only (``skill_guard.SKILL_TOOLS``), and the skill's chart (``show_skill_chart``) always;
* **when**: ``TaskSchedule`` in IST: set times on chosen weekdays, every N hours, or on request only.

Each run is a FurnaceMind conversation of the task's owner (``services.furnacemind``: the same turn as the FurnaceMind
page, its answer, charts and dataset previews stored in ``twin.fm_message``), so the owner can open it in FurnaceMind
and ask a follow-up. ``twin.fm_task_run`` records the run: trigger (schedule / user), state, the conversation, the
answer's first lines.

The worker runs it (job ``fm.task``, ``worker/kinds/fm_tasks.py``); its dispatcher (``dispatch``, every 30 s) takes the
slots that are due: a slot more than ``CATCH_UP`` old (the worker was not running) and a slot that comes while the
task's previous run is still going are recorded as skipped. A run with no end after ``STALE`` is closed as failed.

Saves and deletes are audited (``fm.task.save``, ``fm.task.delete``). Every signed-in user reads the tasks and their
answers; a supervisor creates tasks and runs them, and changes or deletes their own (an administrator any).
No Streamlit (tests/test_services_architecture.py).
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, field_validator, model_validator

from data.twin.models import FmTask, FmTaskRun
from data.twin.repositories import Actor, NotFound, TwinStore

log = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
#: Job kind of a run (``services.jobs``).
JOB_KIND = "fm.task"
#: A slot the dispatcher finds older than this is not run (the worker was not running at the time).
CATCH_UP = timedelta(minutes=30)
#: A run with no end after this long is closed as failed (the worker stopped while it ran or before it started).
STALE = timedelta(minutes=30)
MAX_TASKS = 50
RUNS_SHOWN = 30
SUMMARY_CHARS = 600
INSTRUCTION_CHARS = 4_000
#: Hours an "every N hours" schedule may take: divisors of 24, so the slots fall on the same times every day.
INTERVAL_HOURS = (1, 2, 3, 4, 6, 8, 12, 24)
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
ReasoningLevel = Literal["Low", "Medium", "High"]
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


class TaskError(ValueError):
    """A task that cannot be saved or run as given (422 / 409 by the route)."""


class TaskBusy(TaskError):
    """The task's previous run has not ended (409)."""


# --------------------------------------------------------------------------------------------------------- tools


class ToolOption(BaseModel):
    name: str = Field(..., description="Tool name of the agent")
    label: str
    group: str = Field(..., description="Group of the run form")
    description: str
    skill_turn: bool = Field(..., description="A quick skill's turn may use it (plant data only)")


#: The agent's tools as a task offers them (``agents.furnace_tools.get_openai_tool_schemas`` names; a test keeps the
#: two equal), in the run form's order.
TOOLS: tuple[ToolOption, ...] = tuple(
    ToolOption(name=n, label=lb, group=g, description=d, skill_turn=s)
    for n, lb, g, d, s in (
        (
            "fetch_ml_data",
            "Hourly plant dataset",
            "Plant data",
            "Hourly process, charge and laboratory values over a period.",
            True,
        ),
        (
            "fetch_online_data",
            "Live process data",
            "Plant data",
            "The furnace's sensors from the process historian, up to 90 days.",
            True,
        ),
        (
            "fetch_offline_data",
            "Laboratory and reports",
            "Plant data",
            "Hot metal and slag, charge, raw-material chemistry and the daily production report.",
            True,
        ),
        ("load_static_shift_data", "One shift", "Plant data", "The hourly dataset of one 8-hour shift.", True),
        ("merge_furnace_data", "Merge datasets", "Plant data", "Aligns live and laboratory data on time.", True),
        ("concat_datasets", "Join periods", "Plant data", "Joins datasets of consecutive periods.", True),
        ("execute_python_plot", "Charts", "Charts", "Draws a chart of a fetched dataset.", True),
        ("render_heatload_plot", "Heat-load chart", "Charts", "The standard chart of the stave heat loads.", True),
        ("show_skill_chart", "Skill chart", "Charts", "Shows the chart a quick skill prepared.", True),
        (
            "lookup_plant_facts",
            "Plant fact register",
            "Knowledge",
            "Responses, bands and assumptions of the plant's fact register.",
            True,
        ),
        (
            "search_knowledge_docs",
            "Plant documents",
            "Knowledge",
            "Searches the operating documents uploaded to FurnaceMind.",
            True,
        ),
        ("search_shift_history", "Shift history", "Knowledge", "Searches the summaries of earlier shifts.", False),
        (
            "get_twin_snapshot",
            "Digital twin now",
            "Digital twin",
            "The newest hourly twin window: coke burnt and modelled, shaft efficiency.",
            False,
        ),
        ("get_twin_series", "Digital twin history", "Digital twin", "The twin's windows over a period.", False),
        (
            "get_transit",
            "Burden in the furnace",
            "Digital twin",
            "Descent times and the charges on their way to the raceways.",
            False,
        ),
        (
            "get_optimiser_result",
            "Optimiser plan",
            "Digital twin",
            "The newest Blend & Fuel Optimiser plan against today's blend.",
            False,
        ),
    )
)
TOOL_NAMES = frozenset(t.name for t in TOOLS)
_TOOL_LABELS = {t.name: t.label for t in TOOLS}
#: Tools of a new task: the plant data, charts and knowledge (no digital twin).
DEFAULT_TOOLS: tuple[str, ...] = tuple(t.name for t in TOOLS if t.skill_turn)


# ------------------------------------------------------------------------------------------------------ schedule


class TaskSchedule(BaseModel):
    """When a task runs, in IST: ``times`` on ``days`` (0 = Monday), every ``every_hours`` hours at ``minute``
    (from 00:``minute``), or ``manual`` (on request only)."""

    model_config = {"extra": "forbid"}

    kind: Literal["times", "interval", "manual"] = Field("times", description="times, interval or manual")
    times: list[str] = Field(default_factory=list, max_length=12, description="kind times: HH:MM in IST")
    days: list[int] = Field(default_factory=lambda: list(range(7)), description="kind times: weekdays, 0 = Monday")
    every_hours: int | None = Field(None, description=f"kind interval: hours between runs, one of {INTERVAL_HOURS}")
    minute: int = Field(0, ge=0, le=59, description="kind interval: minute of the hour")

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
        if self.kind == "interval" and self.every_hours not in INTERVAL_HOURS:
            raise ValueError(f"every_hours is one of {', '.join(map(str, INTERVAL_HOURS))}")
        return self


def _slots_of_day(schedule: TaskSchedule, day: date) -> list[datetime]:
    """The schedule's slots on one IST day, as aware IST times, in order."""
    if schedule.kind == "times":
        if day.weekday() not in schedule.days:
            return []
        hm = [tuple(int(p) for p in t.split(":")) for t in schedule.times]
    elif schedule.kind == "interval":
        step = schedule.every_hours or 24
        hm = [(h, schedule.minute) for h in range(0, 24, step)]
    else:
        return []
    return [datetime(day.year, day.month, day.day, h, m, tzinfo=IST) for h, m in hm]


def next_run(schedule: TaskSchedule | Mapping[str, Any], after: datetime) -> datetime | None:
    """The first slot strictly after ``after`` (aware), in UTC; None for a schedule on request only."""
    sched = schedule if isinstance(schedule, TaskSchedule) else TaskSchedule.model_validate(schedule)
    if sched.kind == "manual":
        return None
    start = after.astimezone(IST).date()
    for offset in range(8):  # a weekday comes round within a week
        for slot in _slots_of_day(sched, start + timedelta(days=offset)):
            if slot > after:
                return slot.astimezone(UTC)
    return None


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def describe(schedule: TaskSchedule | Mapping[str, Any]) -> str:
    """The schedule in words, e.g. "Every day at 06:15, 14:15 and 22:15 IST"."""
    sched = schedule if isinstance(schedule, TaskSchedule) else TaskSchedule.model_validate(schedule)
    if sched.kind == "manual":
        return "On request only"
    if sched.kind == "interval":
        hours = sched.every_hours or 24
        if hours == 24:
            return f"Every day at 00:{sched.minute:02d} IST"
        first = ", ".join(f"{h:02d}:{sched.minute:02d}" for h in range(0, min(24, 3 * hours), hours))
        return f"Every {hours} h ({first} …) IST" if hours < 12 else f"Every {hours} h ({first}) IST"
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


#: Schedules the run form offers as a start (the shift-end slots follow the shift report of HH:05, so a skill reads
#: the closed shift).
PRESETS: tuple[SchedulePreset, ...] = (
    SchedulePreset(id="shift_end", label="After every shift", schedule=TaskSchedule(times=["06:15", "14:15", "22:15"])),
    SchedulePreset(id="morning", label="Every morning", schedule=TaskSchedule(times=["07:00"])),
    SchedulePreset(id="weekly", label="Weekly, Monday", schedule=TaskSchedule(times=["08:00"], days=[0])),
    SchedulePreset(id="every_4h", label="Every 4 hours", schedule=TaskSchedule(kind="interval", every_hours=4)),
    SchedulePreset(id="manual", label="On request only", schedule=TaskSchedule(kind="manual")),
)


# ------------------------------------------------------------------------------------------------------ the task


class TaskSave(BaseModel):
    """A task as the run form saves it."""

    model_config = {"extra": "forbid"}

    name: str = Field(..., min_length=1, max_length=80, description="Name of the task")
    instruction: str = Field(
        "", max_length=INSTRUCTION_CHARS, description="What FurnaceMind is asked (Markdown); empty with a skill"
    )
    skill: str | None = Field(None, max_length=64, description="Quick skill run first (GET /api/fm/skills slug)")
    tools: list[str] = Field(default_factory=lambda: list(DEFAULT_TOOLS), description="Tools the task may use")
    schedule: TaskSchedule = Field(default_factory=lambda: TaskSchedule(kind="manual"))
    reasoning_level: ReasoningLevel = Field("Medium", description="OpenRouter reasoning profile of its turns")
    enabled: bool = Field(True, description="False: the schedule is paused (a run on request still works)")

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        clean = " ".join(value.split())
        if not clean:
            raise ValueError("a task needs a name")
        return clean

    @field_validator("tools")
    @classmethod
    def _tools(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - TOOL_NAMES)
        if unknown:
            raise ValueError(f"unknown tools: {', '.join(unknown)}")
        order = {t.name: i for i, t in enumerate(TOOLS)}
        return sorted(set(value), key=order.__getitem__)

    @field_validator("skill")
    @classmethod
    def _skill(cls, value: str | None) -> str | None:
        return value.strip().lower() or None if value else None

    @model_validator(mode="after")
    def _something_to_ask(self) -> TaskSave:
        if not self.instruction.strip() and not self.skill:
            raise ValueError("a task needs an instruction, a quick skill, or both")
        return self


class TaskTemplate(TaskSave):
    id: str
    note: str = Field("", description="What the template is for")


#: Starting points of the run form (the demo's tasks, ``scripts/demo_seed.py``).
TEMPLATES: tuple[TaskTemplate, ...] = (
    TaskTemplate(
        id="shift_handover",
        name="Shift handover note",
        skill="shift_pulse",
        instruction=(
            "Turn this into a handover note for the incoming shift: five bullet points at most, the KPIs that moved "
            "with their numbers, what to watch in the next 8 hours, and one action with its expected effect."
        ),
        schedule=TaskSchedule(times=["06:15", "14:15", "22:15"]),
        note="Shift Pulse after every shift, written as a handover note.",
    ),
    TaskTemplate(
        id="thermal_morning",
        name="Morning thermal watch",
        skill="thermal_watch",
        schedule=TaskSchedule(times=["07:00"]),
        note="Hot-metal temperature and silicon of the last 24 h against the plant limits, every morning.",
    ),
    TaskTemplate(
        id="fuel_review",
        name="Daily fuel review",
        skill="fuel_drivers",
        instruction=(
            "List the three levers with the largest effect on tomorrow's fuel rate, each with its expected effect in "
            "kg/tHM and how sure the data are."
        ),
        schedule=TaskSchedule(times=["08:00"]),
        note="Fuel Drivers every morning, ending in three levers for the day.",
    ),
    TaskTemplate(
        id="wall_heat",
        name="Wall heat check",
        skill="wall_heat_map",
        schedule=TaskSchedule(kind="interval", every_hours=4, minute=5),
        note="Stave heat loads by row and quadrant every 4 hours.",
    ),
    TaskTemplate(
        id="twin_brief",
        name="Digital twin and plan brief",
        instruction=(
            "Summarise the newest digital-twin window (coke burnt against modelled, shaft efficiency) and the newest "
            "optimiser plan against today's blend in six bullet points with numbers, and say whether the plan still "
            "fits what the furnace is doing."
        ),
        tools=[*DEFAULT_TOOLS, "get_twin_snapshot", "get_twin_series", "get_transit", "get_optimiser_result"],
        schedule=TaskSchedule(times=["06:30"]),
        note="The twin and the optimiser's plan in one morning brief (digital-twin tools).",
    ),
    TaskTemplate(
        id="weekly_trials",
        name="Weekly trial board",
        skill="trial_board",
        schedule=TaskSchedule(times=["09:00"], days=[0]),
        note="The open trials and what each would settle, every Monday.",
    ),
)


# ------------------------------------------------------------------------------------------------------- views


class TaskRunView(BaseModel):
    id: int
    task_id: str
    trigger: Literal["schedule", "user"]
    requested_by: str
    scheduled_for: datetime | None = Field(None, description="The slot a scheduled run served (UTC)")
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    status: Literal["queued", "running", "complete", "failed", "skipped"]
    conversation_id: str | None = Field(None, description="FurnaceMind conversation with the answer")
    job_id: str | None = None
    summary: str = Field("", description="First lines of the answer (Markdown)")
    error: str | None = None
    duration_s: float | None = Field(None, description="Time the turns took, s")
    tool_calls: int | None = Field(None, description="Tool calls of the turns, count")
    figures: int | None = Field(None, description="Charts in the answer, count")
    datasets: int | None = Field(None, description="Dataset previews in the answer, count")
    model: str | None = None


class TaskView(BaseModel):
    id: str
    owner: str
    name: str
    instruction: str
    skill: str | None
    tools: list[str]
    schedule: TaskSchedule
    schedule_text: str = Field(..., description="The schedule in words")
    reasoning_level: ReasoningLevel
    enabled: bool
    created_at: datetime
    updated_at: datetime
    next_run_at: datetime | None = Field(None, description="Next slot the schedule runs (UTC); null: none")
    last_run_at: datetime | None = None
    last_run: TaskRunView | None = Field(None, description="The newest run")


class TaskOptions(BaseModel):
    tools: list[ToolOption]
    default_tools: list[str]
    presets: list[SchedulePreset]
    templates: list[TaskTemplate]
    reasoning_levels: list[str]
    interval_hours: list[int]
    max_tasks: int


def options() -> TaskOptions:
    return TaskOptions(
        tools=list(TOOLS),
        default_tools=list(DEFAULT_TOOLS),
        presets=list(PRESETS),
        templates=list(TEMPLATES),
        reasoning_levels=["Low", "Medium", "High"],
        interval_hours=list(INTERVAL_HOURS),
        max_tasks=MAX_TASKS,
    )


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
        error=row.error,
        duration_s=meta.get("duration_s"),
        tool_calls=meta.get("tool_calls"),
        figures=meta.get("figures"),
        datasets=meta.get("datasets"),
        model=meta.get("model"),
    )


def task_view(row: FmTask, last: FmTaskRun | None = None) -> TaskView:
    schedule = TaskSchedule.model_validate(row.schedule or {"kind": "manual"})
    return TaskView(
        id=str(row.id),
        owner=row.owner,
        name=row.name,
        instruction=row.instruction or "",
        skill=row.skill,
        tools=list(row.tools or []),
        schedule=schedule,
        schedule_text=describe(schedule) + ("" if row.enabled or schedule.kind == "manual" else " (paused)"),
        reasoning_level=row.reasoning_level,  # type: ignore[arg-type]
        enabled=row.enabled,
        created_at=_aware(row.created_at),  # type: ignore[arg-type]
        updated_at=_aware(row.updated_at),  # type: ignore[arg-type]
        next_run_at=_aware(row.next_run_at),
        last_run_at=_aware(row.last_run_at),
        last_run=run_view(last) if last is not None else None,
    )


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def list_tasks(store: TwinStore) -> list[TaskView]:
    rows = store.fm_tasks.list(limit=MAX_TASKS)
    latest = store.fm_tasks.latest_runs(r.id for r in rows)
    return [task_view(r, latest.get(r.id)) for r in rows]


def get_task(store: TwinStore, task_id: str) -> TaskView:
    row = store.fm_tasks.get(task_id)
    if row is None:
        raise NotFound(f"no FurnaceMind task {task_id}")
    latest = store.fm_tasks.latest_runs([row.id])
    return task_view(row, latest.get(row.id))


# ------------------------------------------------------------------------------------------------------- writes

FIELDS = (
    "owner",
    "name",
    "instruction",
    "skill",
    "tools",
    "schedule",
    "reasoning_level",
    "enabled",
    "next_run_at",
)


def may_change(row: FmTask, actor: Actor) -> bool:
    """The task's owner or an administrator may change or delete it."""
    return row.owner == actor.name or actor.role == "admin"


def save_task(
    store: TwinStore,
    actor: Actor,
    body: TaskSave,
    *,
    task_id: str | None = None,
    owner_id: str | None = None,
    known_skills: Iterable[str] | None = None,
    now: datetime | None = None,
) -> TaskView:
    """Create a task of ``actor``, or change one (its owner or an administrator; ``NotFound`` otherwise), with its
    audit row (``fm.task.save``). ``known_skills``: the active quick-skill slugs (a skill not among them is refused).
    The next slot is computed from ``now``."""
    from services import audit

    when = now or datetime.now(UTC)
    if body.skill and known_skills is not None and body.skill not in set(known_skills):
        raise TaskError(f"no active quick skill {body.skill!r}")
    if task_id is None:
        if len(store.fm_tasks.list(limit=MAX_TASKS + 1)) >= MAX_TASKS:
            raise TaskError(f"at most {MAX_TASKS} tasks: delete one first")
        key = uuid.uuid4()
    else:
        existing = store.fm_tasks.get(task_id)
        if existing is None or not may_change(existing, actor):
            raise NotFound(f"no FurnaceMind task {task_id} that {actor.name} may change")
        key = existing.id
    next_at = next_run(body.schedule, when) if body.enabled else None
    with audit.admin_write(store, actor, "fm.task.save", "fm_task", key, details={"name": body.name}, at=when) as w:
        row = w.session.get(FmTask, key, with_for_update=True)
        if task_id is not None and (row is None or not may_change(row, actor)):
            raise NotFound(f"no FurnaceMind task {task_id} that {actor.name} may change")
        w.before = audit.row_values(row, include=FIELDS) if row is not None else None
        if row is None:
            row = FmTask(id=key, owner=actor.name, owner_id=owner_id, created_at=when)
            w.session.add(row)
        row.name = body.name
        row.instruction = body.instruction.strip()
        row.skill = body.skill
        row.tools = list(body.tools)
        row.schedule = body.schedule.model_dump(mode="json")
        row.reasoning_level = body.reasoning_level
        row.enabled = body.enabled
        row.next_run_at = next_at
        row.updated_at = when
        w.session.flush()
        w.after = audit.row_values(row, include=FIELDS)
    return get_task(store, str(key))


def delete_task(store: TwinStore, actor: Actor, task_id: str, *, now: datetime | None = None) -> None:
    """Delete a task (its owner or an administrator) and its runs, with the audit row (``fm.task.delete``). The runs'
    conversations stay with their owner."""
    from services import audit

    existing = store.fm_tasks.get(task_id)
    if existing is None or not may_change(existing, actor):
        raise NotFound(f"no FurnaceMind task {task_id} that {actor.name} may change")
    with audit.admin_write(store, actor, "fm.task.delete", "fm_task", existing.id, at=now) as w:
        row = w.session.get(FmTask, existing.id, with_for_update=True)
        if row is None:
            raise NotFound(f"no FurnaceMind task {task_id}")
        w.before = audit.row_values(row, include=FIELDS)
        w.after = None
        w.session.delete(row)


def request_run(store: TwinStore, task_id: str, requested_by: str, *, now: datetime | None = None) -> FmTaskRun:
    """A run on request, queued for the worker (the caller submits its job). ``TaskBusy`` while a run of the task has
    not ended."""
    row = store.fm_tasks.get(task_id)
    if row is None:
        raise NotFound(f"no FurnaceMind task {task_id}")
    expire_stale(store, now=now)
    if store.fm_tasks.active_run(row.id) is not None:
        raise TaskBusy("the task's previous run has not ended yet")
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


def dispatch(store: TwinStore, now: datetime | None = None) -> list[FmTaskRun]:
    """Take the due slots of every enabled task (the worker's dispatcher, every 30 s): move each task on to its next
    slot and return the runs queued for the worker (the caller submits their jobs). A slot older than ``CATCH_UP`` and
    one that comes while the task's previous run has not ended are recorded as skipped."""
    when = now or datetime.now(UTC)
    expire_stale(store, now=when)
    queued: list[FmTaskRun] = []
    for task in store.fm_tasks.due(when):
        slot = _aware(task.next_run_at)
        assert slot is not None
        try:
            following = next_run(task.schedule or {"kind": "manual"}, when)
        except ValueError:  # a schedule that no longer validates: stop scheduling it
            following = None
        if not store.fm_tasks.claim(task.id, slot, following):
            continue  # another dispatcher took it, or the task was saved meanwhile
        if when - slot > CATCH_UP:
            reason = f"Not run: the worker was not running at {_ist(slot)}."
        elif store.fm_tasks.active_run(task.id) is not None:
            reason = f"Not run at {_ist(slot)}: the previous run had not ended."
        else:
            queued.append(
                store.fm_tasks.add_run(task.id, trigger="schedule", requested_by="scheduler", scheduled_for=slot)
            )
            continue
        store.fm_tasks.add_run(
            task.id, trigger="schedule", requested_by="scheduler", scheduled_for=slot, status="skipped", error=reason
        )
        log.info("FurnaceMind task %s: %s", task.name, reason)
    return queued


# ----------------------------------------------------------------------------------------------------- execute


@dataclass
class _Collected:
    errors: list[str]

    def __call__(self, event: Any) -> None:
        if getattr(event, "type", None) == "error":
            self.errors.append(f"{getattr(event, 'title', 'Error')}: {getattr(event, 'detail', '')}".strip(": "))


def closed_shift(at: datetime) -> tuple[date, str]:
    """The shift a task's skill reports on: the one before the shift running at ``at`` (IST date, label), so a
    handover at 14:15 reads shift A complete rather than the first 15 minutes of B. Page 7 opens on the running one."""
    from utils.shift_windows import last_completed_shift, previous_shift

    return previous_shift(*last_completed_shift(at.astimezone(IST)))


def system_note(task: FmTask, *, slot: datetime | None, tools: Iterable[str], at: datetime) -> str:
    """The rules of a task's turn, appended to the system prompt."""
    when = f"scheduled for {_ist(slot)}" if slot is not None else f"started on request at {_ist(at)}"
    names = [_TOOL_LABELS.get(t, t) + f" ({t})" for t in tools]
    offered = ", ".join(names) if names else "none: answer from the question and the conversation only"
    return (
        f"SCHEDULED TASK '{task.name}', {when}.\n"
        "- Nobody is reading while you work: answer completely in one message and never ask a question back.\n"
        "- Say which period your figures cover, with IST times, and give every number its unit.\n"
        f"- Tools of this run: {offered}. No other tool is available in this run."
    )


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


def execute_run(
    store: TwinStore,
    run_id: int,
    *,
    progress: Callable[[float, str], None] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> TaskRunView:
    """Run a queued run (in the worker's thread): a FurnaceMind conversation of the task's owner, the skill's turn
    and the instruction's turn with the task's tools only, then the run's state, conversation and summary. A turn
    that fails ends the run as failed (the conversation keeps what was stored)."""
    from services import furnacemind as fm

    report = progress or (lambda fraction, message: None)
    run = store.fm_tasks.run(run_id)
    if run is None:
        raise NotFound(f"no run {run_id}")
    task = store.fm_tasks.get(run.task_id)
    if task is None:
        raise NotFound(f"the task of run {run_id} was deleted")
    if run.status not in ("queued", "running"):
        return run_view(run)
    started = now()
    t0 = time.monotonic()
    allowed = [t for t in (task.tools or []) if t in TOOL_NAMES]
    snapshot = {
        "task": {
            "name": task.name,
            "instruction": task.instruction,
            "skill": task.skill,
            "tools": allowed,
            "reasoning_level": task.reasoning_level,
        }
    }
    title = f"Task: {task.name} · {_ist(_aware(run.scheduled_for) or started)}"
    shift = closed_shift(_aware(run.scheduled_for) or started)
    if task.skill:
        snapshot["task"]["shift"] = f"{shift[0].isoformat()} {shift[1]}"
    conversation = fm.create_conversation(
        store, owner=task.owner, owner_id=task.owner_id, reasoning_level=task.reasoning_level, title=title
    )
    store.fm_tasks.update_run(
        run.id, status="running", started_at=started, conversation_id=uuid.UUID(conversation.id), meta=snapshot
    )
    slot = _aware(run.scheduled_for)
    errors: list[str] = []
    answer: Any = None
    tool_calls = 0
    turns: list[tuple[str, str | None, str]] = []
    if task.skill:
        turns.append(("skill", task.skill, ""))
    if (task.instruction or "").strip():
        turns.append(("instruction", None, task.instruction.strip()))
    try:
        for index, (kind, skill, content) in enumerate(turns):
            report(0.1 + 0.8 * index / len(turns), "Running the quick skill" if kind == "skill" else "Answering")
            row = store.fm.get(conversation.id)
            offered = frozenset([*allowed, "show_skill_chart"] if kind == "skill" else allowed)
            request = fm.begin_turn(
                store,
                row,
                content=content,
                reasoning_level=task.reasoning_level,
                user_id=task.owner_id,
                skill=skill,
                shift=shift if skill else None,
            )
            request.allowed_tools = offered
            request.system_note = system_note(task, slot=slot, tools=sorted(offered), at=started)
            collected = _Collected(errors)
            message = fm.run_turn_sync(store, request, collected)
            if message is None:
                break
            answer = message
            tool_calls += int((message.meta or {}).get("tool_calls") or 0)
            if message.status == "failed":
                errors.append("The model was not available; the answer says so.")
                break
    except Exception as exc:  # noqa: BLE001 - the run records the failure; the worker log has the trace
        log.exception("FurnaceMind task %s, run %s failed", task.name, run.id)
        errors.append(f"{type(exc).__name__}: {exc}")
    figures, datasets = (0, 0)
    if answer is not None:
        convo = fm.load_conversation(store, conversation.id)
        for m in convo.messages if convo is not None else []:
            if m.role == "assistant":
                f, d = _figures(m)
                figures, datasets = figures + f, datasets + d
    finished = now()
    meta = {
        "duration_s": round(time.monotonic() - t0, 1),
        "tool_calls": tool_calls,
        "figures": figures,
        "datasets": datasets,
        "model": getattr(answer, "model", None),
    }
    final = store.fm_tasks.update_run(
        run.id,
        status="failed" if errors or answer is None else "complete",
        finished_at=finished,
        summary=summary_of(getattr(answer, "content", "") or ""),
        error="; ".join(errors)[:2000] or (None if answer is not None else "No answer was stored."),
        meta=meta,
    )
    report(1.0, "Done")
    assert final is not None
    return run_view(final)


__all__ = [
    "CATCH_UP",
    "DEFAULT_TOOLS",
    "JOB_KIND",
    "PRESETS",
    "STALE",
    "TEMPLATES",
    "TOOLS",
    "TOOL_NAMES",
    "TaskBusy",
    "TaskError",
    "TaskOptions",
    "TaskRunView",
    "TaskSave",
    "TaskSchedule",
    "TaskTemplate",
    "TaskView",
    "delete_task",
    "describe",
    "dispatch",
    "execute_run",
    "expire_stale",
    "get_task",
    "list_tasks",
    "next_run",
    "options",
    "request_run",
    "run_detail",
    "run_view",
    "save_task",
    "summary_of",
    "system_note",
    "task_view",
]
