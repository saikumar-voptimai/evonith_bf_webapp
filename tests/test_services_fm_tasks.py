"""Scheduled FurnaceMind tasks (``services.fm_tasks``, 11 Dec 2026): the schedule in IST, saves with their audit rows,
the dispatcher's slots (run, skipped when late or busy, claimed once), stale runs, and a run end to end on the agent
service with the scripted model: the task's tools only (the agent loop refuses any other), the task's rules in the
system prompt, the skill's turn before the instruction's, and the answer stored as the owner's conversation."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from data.twin.models import AuditLog
from data.twin.repositories import Actor, NotFound
from services import fm_tasks as svc
from services import furnacemind as fm
from tests import furnacemind_fakes as fakes
from tests.test_api_furnacemind import PLOT, sqlite_store

IST = svc.IST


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


# ------------------------------------------------------------------------------------------------------ schedule


def test_set_times_run_at_the_next_slot_in_ist() -> None:
    shifts = svc.TaskSchedule(times=["22:15", "06:15", "14:15"])
    assert shifts.times == ["06:15", "14:15", "22:15"]
    assert svc.next_run(shifts, ist(2026, 12, 11, 10, 0)) == ist(2026, 12, 11, 14, 15).astimezone(UTC)
    assert svc.next_run(shifts, ist(2026, 12, 11, 14, 15)) == ist(2026, 12, 11, 22, 15)  # strictly after
    assert svc.next_run(shifts, ist(2026, 12, 11, 22, 20)) == ist(2026, 12, 12, 6, 15)
    monday = svc.TaskSchedule(times=["08:00"], days=[0])
    assert svc.next_run(monday, ist(2026, 12, 8, 9, 0)) == ist(2026, 12, 14, 8, 0)  # Tue 8 Dec -> Mon 14 Dec
    every4 = svc.TaskSchedule(kind="interval", every_hours=4, minute=15)
    assert svc.next_run(every4, ist(2026, 12, 11, 5, 0)) == ist(2026, 12, 11, 8, 15)
    assert svc.next_run(every4, ist(2026, 12, 11, 23, 0)) == ist(2026, 12, 12, 0, 15)
    assert svc.next_run(svc.TaskSchedule(kind="manual"), ist(2026, 12, 11, 5, 0)) is None


def test_schedules_in_words() -> None:
    assert svc.describe(svc.TaskSchedule(times=["06:15", "14:15", "22:15"])) == (
        "Every day at 06:15, 14:15 and 22:15 IST"
    )
    assert svc.describe(svc.TaskSchedule(times=["08:00"], days=[0])) == "Mon at 08:00 IST"
    assert svc.describe(svc.TaskSchedule(times=["07:00"], days=[0, 1, 2, 3, 4])) == "Mon–Fri at 07:00 IST"
    assert svc.describe(svc.TaskSchedule(kind="interval", every_hours=4, minute=5)) == (
        "Every 4 h (00:05, 04:05, 08:05 …) IST"
    )
    assert svc.describe({"kind": "manual"}) == "On request only"


@pytest.mark.parametrize(
    "schedule",
    [
        {"kind": "times", "times": []},
        {"kind": "times", "times": ["24:00"]},
        {"kind": "times", "times": ["06:00"], "days": []},
        {"kind": "times", "times": ["06:00"], "days": [7]},
        {"kind": "interval", "every_hours": 5},
        {"kind": "weekly"},
    ],
)
def test_a_schedule_that_cannot_run_is_refused(schedule) -> None:
    with pytest.raises(ValidationError):
        svc.TaskSchedule.model_validate(schedule)


def test_a_task_needs_something_to_ask_and_known_tools() -> None:
    with pytest.raises(ValidationError, match="instruction, a quick skill"):
        svc.TaskSave(name="x")
    with pytest.raises(ValidationError, match="unknown tools"):
        svc.TaskSave(name="x", instruction="q", tools=["fetch_everything"])
    task = svc.TaskSave(name="  Shift   note ", skill=" Shift_Pulse ", tools=["get_transit", "fetch_ml_data"])
    assert (task.name, task.skill, task.tools) == ("Shift note", "shift_pulse", ["fetch_ml_data", "get_transit"])
    assert all(svc.TaskSave.model_validate(t.model_dump(exclude={"id", "note"})) for t in svc.TEMPLATES)


def test_the_tool_list_is_the_agents() -> None:
    from agents.furnace_tools import get_openai_tool_schemas

    assert svc.TOOL_NAMES == {t["function"]["name"] for t in get_openai_tool_schemas()}
    from agents.furnacemind.skill_guard import SKILL_TOOLS

    assert {t.name for t in svc.TOOLS if t.skill_turn} == SKILL_TOOLS & svc.TOOL_NAMES


# ------------------------------------------------------------------------------------------------------ saving


def test_saves_and_deletes_are_audited_and_owned(store) -> None:
    now = ist(2026, 12, 11, 10, 0)
    body = svc.TaskSave(name="Handover", skill="shift_pulse", schedule=svc.TaskSchedule(times=["14:15"]))
    view = svc.save_task(store, SUP, body, known_skills=["shift_pulse"], now=now)
    assert (view.owner, view.next_run_at, view.schedule_text) == (
        "sup",
        ist(2026, 12, 11, 14, 15),
        ("Every day at 14:15 IST"),
    )
    with pytest.raises(svc.TaskError, match="no active quick skill"):
        svc.save_task(store, SUP, body.model_copy(update={"skill": "gone"}), known_skills=["shift_pulse"], now=now)
    with pytest.raises(NotFound):  # another supervisor's task
        svc.save_task(store, SUP2, body, task_id=view.id, now=now)
    paused = svc.save_task(store, ADM, body.model_copy(update={"enabled": False}), task_id=view.id, now=now)
    assert paused.next_run_at is None and paused.schedule_text.endswith("(paused)") and paused.owner == "sup"
    with pytest.raises(NotFound):
        svc.delete_task(store, SUP2, view.id)
    svc.delete_task(store, SUP, view.id)
    assert svc.list_tasks(store) == []
    with store.sessions() as session:
        rows = session.scalars(select(AuditLog).order_by(AuditLog.id)).all()
    assert [(r.action, r.actor) for r in rows] == [
        ("fm.task.save", "sup"),
        ("fm.task.save", "adm"),
        ("fm.task.delete", "sup"),
    ]
    assert rows[1].before["enabled"] is True and rows[1].after["enabled"] is False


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


def test_a_late_slot_and_a_busy_task_are_recorded_as_skipped(store) -> None:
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


def test_a_run_that_never_ends_is_closed_as_failed(store) -> None:
    task = _task(store, svc.TaskSchedule(kind="manual"), ist(2026, 12, 11, 5, 0))
    run = svc.request_run(store, task.id, "sup", now=ist(2026, 12, 11, 9, 0))
    assert svc.expire_stale(store, now=ist(2026, 12, 11, 9, 20)) == 0
    assert svc.expire_stale(store, now=ist(2026, 12, 11, 9, 31)) == 1
    closed = store.fm_tasks.run(run.id)
    assert closed.status == "failed" and "No answer within 30 min" in closed.error
    svc.request_run(store, task.id, "sup", now=ist(2026, 12, 11, 9, 32))  # the task can run again


# ----------------------------------------------------------------------------------------------------- execute


class OfferedLLM(fakes.ScriptedLLM):
    """The scripted model, recording the tools each call offered."""

    def __init__(self, script: Any = None) -> None:
        super().__init__(script)
        self.offered: list[set[str]] = []

    def chat_completions_stream(self, *, messages, tools=None, tool_choice="auto", on_token=None):  # noqa: ANN001
        self.offered.append({t["function"]["name"] for t in tools or []})
        return super().chat_completions_stream(messages=messages, tools=tools, tool_choice=tool_choice,
                                               on_token=on_token)  # fmt: skip


@pytest.fixture()
def agent(monkeypatch, tmp_path):
    import agents.furnace_tools as ft

    fakes.install_plant_data(monkeypatch, tmp_path)
    llm = OfferedLLM()
    fm.use(
        fm.Dependencies(
            llm=lambda level: llm,
            tools=ft.get_openai_tool_schemas,
            system_prompt=lambda **kw: "test prompt",
            resources=fakes.resources,
            history_window=lambda: 8,
        )
    )
    yield llm
    fm.use(None)


def test_a_run_answers_in_the_owners_conversation_with_the_tasks_tools(store, agent) -> None:
    task = _task(
        store,
        svc.TaskSchedule(kind="manual"),
        ist(2026, 12, 11, 9, 0),
        name="Fuel plot",
        tools=["fetch_ml_data", "execute_python_plot"],
    )
    run = svc.request_run(store, task.id, "sup")
    steps: list[str] = []
    view = svc.execute_run(store, run.id, progress=lambda f, m: steps.append(m))
    assert view.status == "complete" and view.error is None, view.error
    assert (view.figures, view.tool_calls) == (1, 2) and view.summary.startswith("Answer to 'Plot the fuel rate")
    assert steps == ["Answering", "Done"]
    assert agent.offered and all(o == {"fetch_ml_data", "execute_python_plot"} for o in agent.offered)
    system = agent.calls[0][0]["content"]
    assert system.startswith("test prompt") and "SCHEDULED TASK 'Fuel plot', started on request" in system
    assert "No other tool is available in this run." in system

    convo = fm.load_conversation(store, view.conversation_id)
    assert convo.owner == "sup" and convo.title.startswith("Task: Fuel plot · ")
    assert [m.role for m in convo.messages] == ["user", "assistant"] and convo.messages[0].content == PLOT
    assert svc.get_task(store, task.id).last_run.id == run.id
    assert store.fm_tasks.run(run.id).meta["task"]["tools"] == ["fetch_ml_data", "execute_python_plot"]


def test_a_tool_the_task_does_not_offer_is_refused_by_the_agent_loop(store, agent) -> None:
    task = _task(store, svc.TaskSchedule(kind="manual"), ist(2026, 12, 11, 9, 0), tools=["fetch_ml_data"])
    run = svc.request_run(store, task.id, "sup")
    view = svc.execute_run(store, run.id)
    assert view.status == "complete" and view.figures == 0  # the scripted model still asks for the plot
    answer = fm.load_conversation(store, view.conversation_id).messages[-1]
    results = [p for p in answer.parts if p.type == "tool_result"]
    assert [(r.name, r.ok) for r in results] == [("fetch_ml_data", True), ("execute_python_plot", False)]
    assert "not available in this turn" in results[-1].content


def test_a_model_that_is_busy_fails_the_run(store, agent) -> None:
    question = "This question finds the model busy."
    task = _task(store, svc.TaskSchedule(kind="manual"), ist(2026, 12, 11, 9, 0), instruction=question)
    view = svc.execute_run(store, svc.request_run(store, task.id, "sup").id)
    assert view.status == "failed" and "model was not available" in view.error
    assert view.conversation_id is not None  # the conversation keeps what was stored


def test_a_finished_run_is_not_run_again(store, agent) -> None:
    task = _task(store, svc.TaskSchedule(kind="manual"), ist(2026, 12, 11, 9, 0))
    run = svc.request_run(store, task.id, "sup")
    first = svc.execute_run(store, run.id)
    calls = len(agent.calls)
    assert svc.execute_run(store, run.id) == first and len(agent.calls) == calls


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
def test_a_tasks_skill_reads_the_shift_that_closed(at, shift) -> None:
    day, label = svc.closed_shift(at.astimezone(UTC))
    assert (day.isoformat(), label) == shift


def test_the_skill_turn_gets_the_closed_shift_of_the_slot(store, agent, monkeypatch) -> None:
    task = _task(store, svc.TaskSchedule(times=["14:15"]), ist(2026, 12, 11, 10, 0), skill="shift_pulse")
    (run,) = svc.dispatch(store, ist(2026, 12, 11, 14, 15, 20))
    seen: list[dict[str, Any]] = []

    def begin_turn(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs)
        raise RuntimeError("stop after the first turn")

    monkeypatch.setattr(fm, "begin_turn", begin_turn)
    view = svc.execute_run(store, run.id)
    assert view.status == "failed" and "stop after the first turn" in view.error
    assert seen[0]["skill"] == "shift_pulse" and seen[0]["shift"][1] == "A"
    assert seen[0]["shift"][0].isoformat() == "2026-12-11"
    assert store.fm_tasks.run(run.id).meta["task"]["shift"] == "2026-12-11 A"
    assert task.skill == "shift_pulse"
