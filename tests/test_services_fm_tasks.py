"""Scheduled FurnaceMind jobs (``services.fm_tasks``, 11-12 Dec 2026): the schedule in IST (15 minutes to a day, the
earlier ``every_hours``), saves with their audit rows and library checks, the dispatcher's slots (run, missed slots
folded into one skipped run, busy, claimed once), stale runs, and runs end to end on the agent service with the scripted
model: several library skills in order and a pinned version, the job's tools only (the agent loop refuses any
other), the composing turn over the steps' notes, a failing step that leaves the run partial, retries of a busy model,
the fallback model, and a turn that ends without text answered without tools."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from data.twin.models import AuditLog
from data.twin.repositories import Actor, NotFound
from services import fm_skills
from services import fm_tasks as svc
from services import furnacemind as fm
from tests import furnacemind_fakes as fakes
from tests.test_api_furnacemind import PLOT, sqlite_store

IST = svc.IST
BUSY = "This question finds the model busy."
FAST = svc.JobSettings(tries=3, backoff_s=(20.0, 60.0), fallback_models=("Medium", "Low"))


def ist(*args: int) -> datetime:
    return datetime(*args, tzinfo=IST)


SUP = Actor("sup", "supervisor")
SUP2 = Actor("sup2", "supervisor")
ADM = Actor("adm", "admin")


@pytest.fixture()
def store(tmp_path):
    twin = sqlite_store(tmp_path / "twin.db")
    yield twin
    twin.dispose()


def library_skill(store, slug: str, body: str, tools: list[str] | None = None, name: str | None = None) -> None:
    """A published library question skill whose body is a question of the scripted model."""
    fm_skills.create_skill(
        store,
        SUP,
        fm_skills.SkillCreate(
            collection="library",
            slug=slug,
            folder="Tests",
            doc=fm_skills.SkillDoc(
                name=name or slug.replace("_", " ").title(),
                description="A test skill.",
                tools=tools if tools is not None else ["fetch_ml_data", "execute_python_plot"],
                body=body,
            ),
            publish=True,
        ),
    )


# ------------------------------------------------------------------------------------------------------ schedule


def test_set_times_run_at_the_next_slot_in_ist() -> None:
    shifts = svc.TaskSchedule(times=["22:15", "06:15", "14:15"])
    assert shifts.times == ["06:15", "14:15", "22:15"]
    assert svc.next_run(shifts, ist(2026, 12, 11, 10, 0)) == ist(2026, 12, 11, 14, 15).astimezone(UTC)
    assert svc.next_run(shifts, ist(2026, 12, 11, 14, 15)) == ist(2026, 12, 11, 22, 15)  # strictly after
    assert svc.next_run(shifts, ist(2026, 12, 11, 22, 20)) == ist(2026, 12, 12, 6, 15)
    monday = svc.TaskSchedule(times=["08:00"], days=[0])
    assert svc.next_run(monday, ist(2026, 12, 8, 9, 0)) == ist(2026, 12, 14, 8, 0)  # Tue 8 Dec -> Mon 14 Dec
    assert svc.next_run(svc.TaskSchedule(kind="manual"), ist(2026, 12, 11, 5, 0)) is None


def test_intervals_from_15_minutes_and_the_earlier_hours() -> None:
    quarter = svc.TaskSchedule(kind="interval", every_minutes=15, minute=5)
    assert svc.next_run(quarter, ist(2026, 12, 11, 10, 6)) == ist(2026, 12, 11, 10, 20)
    assert svc.next_run(quarter, ist(2026, 12, 11, 23, 51)) == ist(2026, 12, 12, 0, 5)
    assert svc.runs_per_day(quarter) == 96.0
    every4 = svc.TaskSchedule.model_validate({"kind": "interval", "every_hours": 4, "minute": 15})  # a stored one
    assert (every4.every_minutes, every4.minute) == (240, 15)
    assert svc.next_run(every4, ist(2026, 12, 11, 5, 0)) == ist(2026, 12, 11, 8, 15)
    assert svc.next_run(every4, ist(2026, 12, 11, 23, 0)) == ist(2026, 12, 12, 0, 15)
    ninety = svc.TaskSchedule(kind="interval", every_minutes=90)
    assert svc.runs_per_day(ninety) == 16.0 and svc.describe(ninety) == "Every 1.5 h (00:00, 01:30, 03:00 …) IST"
    assert svc.runs_per_day(svc.TaskSchedule(times=["08:00"], days=[0])) == 0.1
    assert svc.runs_per_day(svc.TaskSchedule(kind="manual")) is None


def test_schedules_in_words() -> None:
    assert svc.describe(svc.TaskSchedule(times=["06:15", "14:15", "22:15"])) == (
        "Every day at 06:15, 14:15 and 22:15 IST"
    )
    assert svc.describe(svc.TaskSchedule(times=["08:00"], days=[0])) == "Mon at 08:00 IST"
    assert svc.describe(svc.TaskSchedule(times=["07:00"], days=[0, 1, 2, 3, 4])) == "Mon–Fri at 07:00 IST"
    assert svc.describe(svc.TaskSchedule(kind="interval", every_minutes=240, minute=5)) == (
        "Every 4 h (00:05, 04:05, 08:05 …) IST"
    )
    assert svc.describe(svc.TaskSchedule(kind="interval", every_minutes=15)) == (
        "Every 15 min (00:00, 00:15, 00:30 …) IST"
    )
    assert svc.describe(svc.TaskSchedule(kind="interval", every_minutes=720, minute=30)) == (
        "Every 12 h (00:30, 12:30) IST"
    )
    assert svc.describe({"kind": "manual"}) == "On request only"


@pytest.mark.parametrize(
    "schedule",
    [
        {"kind": "times", "times": []},
        {"kind": "times", "times": ["24:00"]},
        {"kind": "times", "times": ["06:00"], "days": []},
        {"kind": "times", "times": ["06:00"], "days": [7]},
        {"kind": "interval", "every_minutes": 10},  # below 15 minutes
        {"kind": "interval", "every_minutes": 50},  # does not divide the day
        {"kind": "interval", "every_hours": 5},
        {"kind": "interval", "every_minutes": 15, "minute": 20},  # the first run after the first interval
        {"kind": "weekly"},
    ],
)
def test_a_schedule_that_cannot_run_is_refused(schedule) -> None:
    with pytest.raises(ValidationError):
        svc.TaskSchedule.model_validate(schedule)


def test_a_job_needs_something_to_ask_known_tools_and_each_skill_once() -> None:
    with pytest.raises(ValidationError, match="instruction, a skill"):
        svc.TaskSave(name="x")
    with pytest.raises(ValidationError, match="unknown tools"):
        svc.TaskSave(name="x", instruction="q", tools=["fetch_everything"])
    with pytest.raises(ValidationError, match="runs once per job"):
        svc.TaskSave(name="x", skills=[{"slug": "shift_pulse"}, {"slug": "Shift_Pulse"}])
    with pytest.raises(ValidationError):
        svc.TaskSave(name="x", skills=[{"slug": f"skill_{i}"} for i in range(svc.MAX_SKILLS + 1)])
    job = svc.TaskSave(name="  Shift   note ", skill=" Shift_Pulse ", tools=["get_transit", "fetch_ml_data"])
    assert (job.name, job.skills, job.tools) == (
        "Shift note",
        [svc.JobSkill(slug="shift_pulse")],
        ["fetch_ml_data", "get_transit"],
    )
    assert all(svc.TaskSave.model_validate(t.model_dump(exclude={"id", "note"})) for t in svc.TEMPLATES)


def test_the_templates_name_library_skills() -> None:
    library = {slug for slug, _folder, _doc in fm_skills.default_skills("library")}
    for template in svc.TEMPLATES:
        assert {s.slug for s in template.skills} <= library, template.id


def test_the_tool_list_is_the_agents() -> None:
    from agents.furnace_tools import get_openai_tool_schemas

    assert svc.TOOL_NAMES == {t["function"]["name"] for t in get_openai_tool_schemas()}
    from agents.furnacemind.skill_guard import SKILL_TOOLS

    assert {t.name for t in svc.TOOLS if t.skill_turn} == SKILL_TOOLS & svc.TOOL_NAMES


def test_the_options_give_the_models_and_the_library(store) -> None:
    options = svc.options(store)
    assert [m.key for m in options.models] == ["Low", "Medium", "High"]
    assert [m.key for m in options.models if m.recommended] == ["Medium"]
    assert options.interval_minutes[0] == 15 and options.max_skills == 5
    slugs = {s.slug for s in options.library}
    assert {"shift_pulse", "handover_note", "twin_brief"} <= slugs
    pulse = next(s for s in options.library if s.slug == "shift_pulse")
    assert (pulse.folder, pulse.version, pulse.analysis) == ("Plant checks", 1, "shift_pulse")


# ------------------------------------------------------------------------------------------------------ saving


def test_saves_and_deletes_are_audited_owned_and_checked_against_the_library(store) -> None:
    now = ist(2026, 12, 11, 10, 0)
    body = svc.TaskSave(name="Handover", skills=[{"slug": "shift_pulse"}], schedule=svc.TaskSchedule(times=["14:15"]))
    view = svc.save_task(store, SUP, body, now=now)
    assert (view.owner, view.next_run_at, view.schedule_text, view.revision) == (
        "sup",
        ist(2026, 12, 11, 14, 15),
        "Every day at 14:15 IST",
        1,
    )
    assert [(s.slug, s.name, s.published, s.missing) for s in view.skills] == [("shift_pulse", "Shift Pulse", 1, False)]
    with pytest.raises(svc.TaskError, match="the library has no skill 'gone'"):
        svc.save_task(store, SUP, body.model_copy(update={"skills": [svc.JobSkill(slug="gone")]}), now=now)
    with pytest.raises(svc.TaskError, match="library skill 'shift_pulse' has no version 4"):
        svc.save_task(store, SUP, body.model_copy(update={"skills": [svc.JobSkill(slug="shift_pulse", version=4)]}))
    with pytest.raises(NotFound):  # another supervisor's job
        svc.save_task(store, SUP2, body, task_id=view.id, now=now)
    paused = svc.save_task(store, ADM, body.model_copy(update={"enabled": False}), task_id=view.id, now=now)
    assert paused.next_run_at is None and paused.schedule_text.endswith("(paused)") and paused.owner == "sup"
    assert paused.revision == 2
    with pytest.raises(NotFound):
        svc.delete_task(store, SUP2, view.id)
    svc.delete_task(store, SUP, view.id)
    assert svc.list_tasks(store) == []
    with store.sessions() as session:
        rows = session.scalars(select(AuditLog).where(AuditLog.action.like("fm.task.%")).order_by(AuditLog.id)).all()
    assert [(r.action, r.actor) for r in rows] == [
        ("fm.task.save", "sup"),
        ("fm.task.save", "adm"),
        ("fm.task.delete", "sup"),
    ]
    assert rows[1].before["enabled"] is True and rows[1].after["enabled"] is False
    assert rows[1].after["skills"] == [{"slug": "shift_pulse", "version": None}]


def test_a_library_skill_a_job_runs_cannot_be_archived(store) -> None:
    svc.save_task(store, SUP, svc.TaskSave(name="Pulse", skills=[{"slug": "shift_pulse"}]))
    pulse = next(s for s in fm_skills.list_skills(store, "library").skills if s.slug == "shift_pulse")
    assert pulse.used_by == ["Pulse"]
    with pytest.raises(fm_skills.SkillError, match="Scheduled jobs run this skill: Pulse"):
        fm_skills.archive(store, SUP, pulse.id, fm_skills.SkillChange(base_revision=pulse.revision))


# ---------------------------------------------------------------------------------------------------- dispatch


def _task(store, schedule: svc.TaskSchedule, now: datetime, **kw: Any) -> svc.TaskView:
    body = svc.TaskSave(name=kw.pop("name", "T"), instruction=kw.pop("instruction", PLOT), schedule=schedule, **kw)
    return svc.save_task(store, SUP, body, now=now)


def test_the_dispatcher_takes_each_slot_once(store) -> None:
    task = _task(store, svc.TaskSchedule(times=["14:15"]), ist(2026, 12, 11, 10, 0))
    assert svc.dispatch(store, ist(2026, 12, 11, 14, 14)) == []
    (run,) = svc.dispatch(store, ist(2026, 12, 11, 14, 15, 20))
    assert (run.trigger, run.status, run.requested_by) == ("schedule", "queued", "scheduler")
    assert svc.run_view(run).scheduled_for == ist(2026, 12, 11, 14, 15)
    assert svc.get_task(store, task.id).next_run_at == ist(2026, 12, 12, 14, 15)
    assert svc.dispatch(store, ist(2026, 12, 11, 14, 15, 50)) == []  # claimed: not again


def test_a_late_slot_and_a_busy_job_are_recorded_as_skipped(store) -> None:
    task = _task(store, svc.TaskSchedule(times=["06:15", "14:15"]), ist(2026, 12, 11, 5, 0))
    assert svc.dispatch(store, ist(2026, 12, 11, 7, 0)) == []  # 45 min late: the worker was not running
    (skipped,) = store.fm_tasks.runs(task.id)
    assert skipped.status == "skipped" and "worker was not running at 11 Dec 06:15 IST" in skipped.error
    assert svc.get_task(store, task.id).next_run_at == ist(2026, 12, 11, 14, 15)

    svc.request_run(store, task.id, "sup", now=ist(2026, 12, 11, 14, 0))  # still queued at the slot
    with pytest.raises(svc.TaskBusy):
        svc.request_run(store, task.id, "sup", now=ist(2026, 12, 11, 14, 1))
    assert svc.dispatch(store, ist(2026, 12, 11, 14, 15)) == []
    busy = store.fm_tasks.runs(task.id)[0]
    assert busy.status == "skipped" and "previous run had not ended" in busy.error


def test_missed_quarter_hours_fold_into_one_skipped_run_and_the_newest_runs(store) -> None:
    task = _task(store, svc.TaskSchedule(kind="interval", every_minutes=15), ist(2026, 12, 11, 9, 50))
    assert svc.get_task(store, task.id).next_run_at == ist(2026, 12, 11, 10, 0)
    # The worker was down from 10:00 to 10:52: slots 10:00, 10:15, 10:30 and 10:45 are due; 10:45 is 7 min late
    # (the newest slot of an interval is always less than the interval late, so it runs).
    (run,) = svc.dispatch(store, ist(2026, 12, 11, 10, 52))
    assert svc.run_view(run).scheduled_for == ist(2026, 12, 11, 10, 45)
    skipped = [r for r in store.fm_tasks.runs(task.id) if r.status == "skipped"]
    assert len(skipped) == 1 and skipped[0].error == (
        "3 slots not run, 11 Dec 10:00 IST to 11 Dec 10:30 IST: the worker was not running."
    )
    assert svc.get_task(store, task.id).next_run_at == ist(2026, 12, 11, 11, 0)
    # An hourly job whose newest slot is more than 30 min late does not run: 10:00 at 10:45.
    hourly = _task(store, svc.TaskSchedule(kind="interval", every_minutes=60), ist(2026, 12, 11, 9, 50), name="H")
    assert [r.task_id for r in svc.dispatch(store, ist(2026, 12, 11, 10, 45))] == []
    (late,) = store.fm_tasks.runs(hourly.id)
    assert late.status == "skipped" and late.error == "Not run: the worker was not running at 11 Dec 10:00 IST."
    assert svc.catch_up(svc.TaskSchedule(kind="interval", every_minutes=15)) == timedelta(minutes=15)
    assert svc.catch_up(svc.TaskSchedule(times=["06:00"])) == timedelta(minutes=30)


def test_a_run_that_never_ends_is_closed_as_failed(store) -> None:
    task = _task(store, svc.TaskSchedule(kind="manual"), ist(2026, 12, 11, 5, 0))
    run = svc.request_run(store, task.id, "sup", now=ist(2026, 12, 11, 9, 0))
    assert svc.expire_stale(store, now=ist(2026, 12, 11, 9, 35)) == 0
    assert svc.expire_stale(store, now=ist(2026, 12, 11, 9, 41)) == 1
    closed = store.fm_tasks.run(run.id)
    assert closed.status == "failed" and "No answer within 40 min" in closed.error
    svc.request_run(store, task.id, "sup", now=ist(2026, 12, 11, 9, 42))  # the job can run again


# ----------------------------------------------------------------------------------------------------- execute


class OfferedLLM(fakes.ScriptedLLM):
    """The scripted model, recording the tools each call offered (a job's calls are plain: no stream)."""

    def __init__(self, script: Any = None, model: str = "fake/scripted") -> None:
        super().__init__(script)
        self.model = model
        self.offered: list[set[str]] = []

    def chat_completions(self, *, messages, tools=None, tool_choice="auto"):  # noqa: ANN001
        self.offered.append({t["function"]["name"] for t in tools or []})
        return super().chat_completions(messages=messages, tools=tools, tool_choice=tool_choice)


class Flaky:
    """Fails the first ``failures`` calls with a rate limit, then answers as ``inner``."""

    def __init__(self, inner: Any, failures: int) -> None:
        self.inner, self.failures, self.calls = inner, failures, 0
        self.model = inner.model

    def chat_completions(self, **kwargs: Any) -> Any:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("Error code: 429 - rate limited upstream")
        return self.inner.chat_completions(**kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


@pytest.fixture()
def agent(monkeypatch, tmp_path):
    import agents.furnace_tools as ft

    fakes.install_plant_data(monkeypatch, tmp_path)
    llm = OfferedLLM()
    levels: dict[str, Any] = {}
    fm.use(
        fm.Dependencies(
            llm=lambda level: levels.get(level, llm),
            tools=ft.get_openai_tool_schemas,
            system_prompt=lambda **kw: "test prompt",
            resources=fakes.resources,
            history_window=lambda: 8,
        )
    )
    llm.levels = levels  # a test routes a reasoning level to another model
    yield llm
    fm.use(None)


#: The pauses between tries of the last ``execute`` (no real waiting in the tests).
PAUSES: list[float] = []


def execute(store, run_id: int, **kw: Any) -> svc.TaskRunView:
    PAUSES.clear()
    return svc.execute_run(store, run_id, settings=kw.pop("settings", FAST), sleep=PAUSES.append, **kw)


def test_a_run_answers_in_the_owners_conversation_with_the_jobs_tools(store, agent) -> None:
    task = _task(
        store,
        svc.TaskSchedule(kind="manual"),
        ist(2026, 12, 11, 9, 0),
        name="Fuel plot",
        tools=["fetch_ml_data", "execute_python_plot"],
    )
    run = svc.request_run(store, task.id, "sup")
    steps: list[str] = []
    view = execute(store, run.id, progress=lambda f, m: steps.append(m))
    assert view.status == "complete" and view.error is None, view.error
    assert (view.figures, view.tool_calls) == (1, 2) and view.summary.startswith("Answer to 'Plot the fuel rate")
    assert steps == ["Composing the answer", "Done"]
    assert [(s.kind, s.status) for s in view.steps] == [("compose", "complete")]
    assert agent.offered and all(o == {"fetch_ml_data", "execute_python_plot"} for o in agent.offered)
    system = agent.calls[0][0]["content"]
    assert system.startswith("test prompt") and "SCHEDULED JOB 'Fuel plot', started on request" in system
    assert "No other tool is available in this turn." in system

    convo = fm.load_conversation(store, view.conversation_id)
    assert convo.owner == "sup" and convo.title.startswith("Job: Fuel plot · ")
    assert [m.role for m in convo.messages] == ["user", "assistant"] and convo.messages[0].content == PLOT
    assert svc.get_task(store, task.id).last_run.id == run.id
    ran = store.fm_tasks.run(run.id).meta["task"]
    assert ran["tools"] == ["fetch_ml_data", "execute_python_plot"] and ran["revision"] == 1


def test_a_tool_the_job_does_not_allow_is_refused_by_the_agent_loop(store, agent) -> None:
    task = _task(store, svc.TaskSchedule(kind="manual"), ist(2026, 12, 11, 9, 0), tools=["fetch_ml_data"])
    view = execute(store, svc.request_run(store, task.id, "sup").id)
    assert view.status == "complete" and view.figures == 0  # the scripted model still asks for the plot
    answer = fm.load_conversation(store, view.conversation_id).messages[-1]
    results = [p for p in answer.parts if p.type == "tool_result"]
    assert [(r.name, r.ok) for r in results] == [("fetch_ml_data", True), ("execute_python_plot", False)]
    assert "not available in this turn" in results[-1].content


def test_skills_run_in_order_then_the_instruction_over_their_notes(store, agent) -> None:
    library_skill(store, "fuel_plot", PLOT, name="Fuel plot")
    library_skill(store, "unstable_shifts", "Which earlier shifts were unstable?", tools=["search_shift_history"])
    task = svc.save_task(
        store,
        SUP,
        svc.TaskSave(
            name="Morning brief",
            skills=[{"slug": "fuel_plot"}, {"slug": "unstable_shifts"}],
            instruction="Write the morning brief from the notes.",
            tools=["fetch_ml_data", "execute_python_plot"],
        ),
    )
    assert [s.name for s in task.skills] == ["Fuel plot", "Unstable Shifts"]
    progress: list[str] = []
    view = execute(store, svc.request_run(store, task.id, "sup").id, progress=lambda f, m: progress.append(m))
    assert view.status == "complete", view.error
    assert progress == [
        "Step 1 of 2: Fuel plot",
        "Step 2 of 2: Unstable Shifts",
        "Composing the answer",
        "Done",
    ]
    assert [(s.kind, s.slug, s.version, s.status) for s in view.steps] == [
        ("skill", "fuel_plot", 1, "complete"),
        ("skill", "unstable_shifts", 1, "complete"),
        ("compose", None, None, "complete"),
    ]
    # Step 1: the skill's tools the job allows; step 2: its tool is not allowed by the job, so none of it.
    assert agent.offered[0] == {"fetch_ml_data", "execute_python_plot"}
    convo = fm.load_conversation(store, view.conversation_id)
    questions = [m.content for m in convo.messages if m.role == "user"]
    assert questions == [PLOT, "Which earlier shifts were unstable?", "Write the morning brief from the notes."]
    assert convo.messages[0].meta["skill_collection"] == "library"
    compose_system = agent.calls[-1][0]["content"]
    assert "NOTES OF THIS RUN'S STEPS:" in compose_system and "### Fuel plot\nAnswer to 'Plot the fuel rate" in (
        compose_system
    )
    assert "Step 1 of 2: the skill 'Fuel plot' (version 1)" in agent.calls[0][0]["content"]
    assert view.summary.startswith("Answer to 'Write the morning brief")
    meta = store.fm_tasks.run(view.id).meta["task"]
    assert meta["skills"] == [
        {"slug": "fuel_plot", "version": 1, "name": "Fuel plot"},
        {"slug": "unstable_shifts", "version": 1, "name": "Unstable Shifts"},
    ]


def test_a_pinned_version_runs_although_a_later_one_is_published(store, agent) -> None:
    library_skill(store, "fuel_plot", PLOT)
    skill = next(s for s in fm_skills.list_skills(store, "library").skills if s.slug == "fuel_plot")
    doc = fm_skills.SkillDoc(
        name="Fuel plot", description="v2", tools=["fetch_ml_data"], body="Load shift A of 10 October."
    )
    saved = fm_skills.save_draft(store, SUP, skill.id, fm_skills.DraftSave(doc=doc, base_revision=skill.revision))
    fm_skills.publish(store, SUP, skill.id, fm_skills.SkillChange(base_revision=saved.revision))
    pinned = svc.save_task(store, SUP, svc.TaskSave(name="Pinned", skills=[{"slug": "fuel_plot", "version": 1}]))
    latest = svc.save_task(store, SUP, svc.TaskSave(name="Latest", skills=[{"slug": "fuel_plot"}]))
    assert [(s.version, s.published) for s in pinned.skills] == [(1, 2)]
    first = execute(store, svc.request_run(store, pinned.id, "sup").id)
    second = execute(store, svc.request_run(store, latest.id, "sup").id)
    assert (first.steps[0].version, second.steps[0].version) == (1, 2)
    asked = [fm.load_conversation(store, v.conversation_id).messages[0].content for v in (first, second)]
    assert asked == [PLOT, "Load shift A of 10 October."]
    assert [s.kind for s in first.steps] == ["skill"]  # one skill, no instruction: its note is the answer
    assert "This note is the job's answer." in agent.calls[0][0]["content"]


def test_a_step_that_fails_leaves_the_run_partial(store, agent) -> None:
    library_skill(store, "fuel_plot", PLOT, name="Fuel plot")
    library_skill(store, "busy_one", BUSY, name="Busy one")
    task = svc.save_task(
        store,
        SUP,
        svc.TaskSave(name="Two", skills=[{"slug": "busy_one"}, {"slug": "fuel_plot"}], instruction="Sum up."),
    )
    view = execute(store, svc.request_run(store, task.id, "sup").id)
    assert view.status == "partial" and view.summary.startswith("Answer to 'Sum up.'")
    busy = view.steps[0]
    assert (busy.status, busy.retries) == ("failed", 2) and "did not answer after 3 tries" in busy.error
    assert PAUSES == [20.0, 60.0]
    assert view.error.startswith("Busy one: The model did not answer")
    assert [s.status for s in view.steps[1:]] == ["complete", "complete"]


def test_when_the_composing_turn_fails_the_notes_are_the_answer(store, agent) -> None:
    library_skill(store, "fuel_plot", PLOT, name="Fuel plot")
    task = svc.save_task(store, SUP, svc.TaskSave(name="Brief", skills=[{"slug": "fuel_plot"}], instruction=BUSY))
    view = execute(store, svc.request_run(store, task.id, "sup").id)
    assert view.status == "partial" and view.summary.startswith("### Fuel plot")
    assert "Composing the answer:" in view.error


def test_a_busy_model_is_tried_again_and_then_answers(store, agent) -> None:
    agent.levels["Medium"] = Flaky(agent, failures=2)
    task = _task(store, svc.TaskSchedule(kind="manual"), ist(2026, 12, 11, 9, 0))
    view = execute(store, svc.request_run(store, task.id, "sup").id)
    assert view.status == "complete" and view.retries == 2 and view.fallback_used is None
    assert PAUSES == [20.0, 60.0]


def test_after_the_tries_the_fallback_model_answers(store, agent) -> None:
    agent.levels["Medium"] = Flaky(agent, failures=99)
    low = OfferedLLM(model="fake/low")
    agent.levels["Low"] = low
    task = _task(store, svc.TaskSchedule(kind="manual"), ist(2026, 12, 11, 9, 0))
    view = execute(store, svc.request_run(store, task.id, "sup").id)
    assert view.status == "complete" and view.fallback_used == "Low" and view.retries == 2
    assert view.steps[0].fallback_used == "Low" and "fake/low" not in view.model_dump_json()  # the profile, no id
    assert low.offered  # the fallback answered the turn's calls


def test_a_model_that_is_busy_everywhere_fails_the_run(store, agent) -> None:
    task = _task(store, svc.TaskSchedule(kind="manual"), ist(2026, 12, 11, 9, 0), instruction=BUSY)
    view = execute(store, svc.request_run(store, task.id, "sup").id)
    assert view.status == "failed" and "did not answer after 3 tries" in view.error
    assert view.conversation_id is not None  # the conversation keeps what was stored


def test_a_turn_without_a_final_text_is_answered_without_tools(store, agent) -> None:
    question = "Loop over the dataset forever."
    agent.script[question] = [[("fetch_ml_data", {"start_time": "2026-10-01", "columns": ["fuel"]})]] * 12
    task = _task(store, svc.TaskSchedule(kind="manual"), ist(2026, 12, 11, 9, 0), instruction=question)
    view = execute(store, svc.request_run(store, task.id, "sup").id)
    assert view.status == "complete"
    from agents.furnacemind.graph import FINAL_ANSWER_REQUEST

    assert agent.offered[-1] == set()  # the last call offered no tool
    assert view.summary.startswith(f"Answer to '{FINAL_ANSWER_REQUEST}")


def test_a_skill_that_is_gone_is_a_failed_step(store, agent) -> None:
    library_skill(store, "fuel_plot", PLOT)
    task = svc.save_task(store, SUP, svc.TaskSave(name="Gone", skills=[{"slug": "fuel_plot"}], instruction=PLOT))
    with store.sessions.begin() as session:  # the skill left the library after the job was saved
        from data.twin.models import FmSkill

        row = session.scalars(select(FmSkill).where(FmSkill.slug == "fuel_plot")).one()
        row.archived_at = datetime.now(UTC)
    assert svc.get_task(store, task.id).skills[0].missing
    view = execute(store, svc.request_run(store, task.id, "sup").id)
    assert view.status == "partial" and view.steps[0].status == "failed"
    assert view.steps[0].error == "The library has no published version of this skill."


def test_a_finished_run_is_not_run_again(store, agent) -> None:
    task = _task(store, svc.TaskSchedule(kind="manual"), ist(2026, 12, 11, 9, 0))
    run = svc.request_run(store, task.id, "sup")
    first = execute(store, run.id)
    calls = len(agent.calls)
    assert execute(store, run.id) == first and len(agent.calls) == calls


@pytest.mark.parametrize(
    ("at", "shift"),
    [
        (ist(2026, 12, 11, 14, 15), ("2026-12-11", "A")),  # the handover slot after shift A
        (ist(2026, 12, 11, 22, 15), ("2026-12-11", "B")),
        (ist(2026, 12, 12, 6, 15), ("2026-12-11", "C")),  # C is dated by its start, 22:00 the day before
        (ist(2026, 12, 12, 3, 0), ("2026-12-11", "B")),  # inside C: the shift before it
        (ist(2026, 12, 11, 10, 0), ("2026-12-10", "C")),
    ],
)
def test_a_jobs_skill_reads_the_shift_that_closed(at, shift) -> None:
    day, label = svc.closed_shift(at.astimezone(UTC))
    assert (day.isoformat(), label) == shift


def test_the_skill_turn_gets_the_closed_shift_of_the_slot(store, agent, monkeypatch) -> None:
    task = _task(store, svc.TaskSchedule(times=["14:15"]), ist(2026, 12, 11, 10, 0), skills=[{"slug": "shift_pulse"}])
    (run,) = svc.dispatch(store, ist(2026, 12, 11, 14, 15, 20))
    seen: list[dict[str, Any]] = []

    def begin_turn(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs)
        raise RuntimeError("stop at every turn")

    monkeypatch.setattr(fm, "begin_turn", begin_turn)
    view = execute(store, run.id)
    assert view.status == "failed" and "stop at every turn" in view.error
    pick = seen[0]["skill"]
    assert (pick.slug, pick.collection, pick.version) == ("shift_pulse", "library", 1)
    assert seen[0]["shift"][1] == "A" and seen[0]["shift"][0].isoformat() == "2026-12-11"
    assert store.fm_tasks.run(run.id).meta["task"]["shift"] == "2026-12-11 A"
    assert [s.slug for s in task.skills] == ["shift_pulse"]
