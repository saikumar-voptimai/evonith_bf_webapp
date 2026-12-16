"""The run of a scheduled FurnaceMind job as a LangGraph workflow (user request of 11 Dec 2026).

A job sits one level above a skill: it runs several library skills one after another, then its own instruction over
their notes. The graph holds the order and the rules of a run; the turns themselves come from ``JobHooks`` (the
service ``services.fm_tasks``: FurnaceMind turns of the job's owner with the job's tools).

    prepare ─▶ skill_step ⟲ ─▶ compose ─▶ check ─▶ END
       │            └──────────────────────▲
       └────────────────────────────────────┘ (no skill)

* **prepare** pins each skill's version for the run and says whether a composing turn follows (an instruction, or
  more than one skill).
* **skill_step** runs one skill (its note); a step that fails does not stop the run. A step is not started once the
  run has taken ``budget_s``: it and the rest are recorded as skipped.
* **compose** runs the instruction (or "combine the notes") with the notes of the steps before it.
* **check** sets the answer and the state: *complete* when every step answered, *partial* when some did (a composing
  turn that failed leaves the notes, joined, as the answer), *failed* when there is no answer.

No checkpointer: a run is short and the twin store keeps what each turn stored.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypedDict

from langgraph.graph import END, StateGraph

StepState = Literal["complete", "failed", "skipped"]
RunState = Literal["complete", "partial", "failed"]


@dataclass(frozen=True)
class StepPlan:
    """One skill of the run, version pinned (``version`` None: it could not be resolved, ``error`` says why)."""

    slug: str
    name: str
    version: int | None
    error: str | None = None


@dataclass
class StepOutcome:
    """What one turn of the run gave."""

    status: StepState
    text: str = ""
    duration_s: float = 0.0
    tool_calls: int = 0
    figures: int = 0
    datasets: int = 0
    error: str | None = None
    retries: int = 0
    fallback_used: str | None = None
    #: Credits the turn used (None: not counted).
    credits: float | None = None
    #: The answer's message in the run's conversation (None: the turn stored none).
    seq: int | None = None


@dataclass
class JobPlan:
    steps: list[StepPlan]
    compose: bool


@dataclass
class JobResult:
    status: RunState
    answer: str
    steps: list[tuple[StepPlan, StepOutcome]]
    compose: StepOutcome | None
    errors: list[str] = field(default_factory=list)


class JobHooks(Protocol):
    def prepare(self) -> JobPlan: ...

    def run_skill(self, index: int, step: StepPlan, total: int) -> StepOutcome: ...

    def run_compose(self, notes: Sequence[tuple[str, str]]) -> StepOutcome: ...

    def elapsed(self) -> float: ...


class JobRunState(TypedDict, total=False):
    hooks: Any
    budget_s: float
    note_chars: int
    plan: JobPlan
    index: int
    outcomes: list[StepOutcome]
    composed: StepOutcome | None
    result: JobResult


def cut(text: str, limit: int) -> str:
    """``text`` cut at a word near ``limit`` characters."""
    clean = (text or "").strip()
    if len(clean) <= limit:
        return clean
    return clean[:limit].rsplit(" ", 1)[0].rstrip(",;:") + " …"


def _prepare(state: JobRunState) -> JobRunState:
    state["plan"] = state["hooks"].prepare()
    state["index"] = 0
    state["outcomes"] = []
    state["composed"] = None
    return state


def _skill_step(state: JobRunState) -> JobRunState:
    hooks, plan, index = state["hooks"], state["plan"], state["index"]
    step = plan.steps[index]
    if hooks.elapsed() > state["budget_s"]:
        reason = f"Not run: the run had taken {int(state['budget_s'] // 60)} min."
        for _rest in plan.steps[index:]:
            state["outcomes"].append(StepOutcome(status="skipped", error=reason))
        state["index"] = len(plan.steps)
        return state
    if step.version is None:
        outcome = StepOutcome(status="failed", error=step.error or "The skill has no published version.")
    else:
        try:
            outcome = hooks.run_skill(index, step, len(plan.steps))
        except Exception as exc:  # noqa: BLE001 - one step's failure is recorded; the run goes on
            outcome = StepOutcome(status="failed", error=f"{type(exc).__name__}: {exc}")
    state["outcomes"].append(outcome)
    state["index"] = index + 1
    return state


def _notes(state: JobRunState) -> list[tuple[str, str]]:
    limit = int(state.get("note_chars") or 4000)
    return [
        (step.name, cut(outcome.text, limit))
        for step, outcome in zip(state["plan"].steps, state["outcomes"], strict=False)
        if outcome.status == "complete" and outcome.text.strip()
    ]


def _compose(state: JobRunState) -> JobRunState:
    hooks = state["hooks"]
    if hooks.elapsed() > state["budget_s"] + 120:  # the composing turn may run a little past the budget, not far
        state["composed"] = StepOutcome(status="skipped", error="Not run: the run took too long.")
        return state
    try:
        state["composed"] = hooks.run_compose(_notes(state))
    except Exception as exc:  # noqa: BLE001 - the notes stay the answer
        state["composed"] = StepOutcome(status="failed", error=f"{type(exc).__name__}: {exc}")
    return state


def _check(state: JobRunState) -> JobRunState:
    plan, outcomes, compose = state["plan"], state["outcomes"], state.get("composed")
    errors = [
        f"{step.name}: {outcome.error}"
        for step, outcome in zip(plan.steps, outcomes, strict=False)
        if outcome.status != "complete" and outcome.error
    ]
    answer = ""
    if compose is not None and compose.status == "complete":
        answer = compose.text
    elif compose is not None:
        errors.append(f"Composing the answer: {compose.error or 'no answer'}")
        notes = _notes(state)
        answer = "\n\n".join(f"### {name}\n\n{text}" for name, text in notes)
    elif outcomes and outcomes[0].status == "complete":  # one skill, no instruction: its note is the answer
        answer = outcomes[0].text
    every = all(o.status == "complete" for o in outcomes) and (compose is None or compose.status == "complete")
    status: RunState = "failed" if not answer.strip() else ("complete" if every else "partial")
    state["result"] = JobResult(
        status=status,
        answer=answer,
        steps=list(zip(plan.steps, outcomes, strict=False)),
        compose=compose,
        errors=errors,
    )
    return state


def _after_step(state: JobRunState) -> str:
    plan = state["plan"]
    if state["index"] < len(plan.steps):
        return "skill_step"
    return "compose" if plan.compose else "check"


def build_job_graph() -> Any:
    graph = StateGraph(JobRunState)
    graph.add_node("prepare", _prepare)
    graph.add_node("skill_step", _skill_step)
    graph.add_node("compose", _compose)
    graph.add_node("check", _check)
    graph.set_entry_point("prepare")
    routes = {"skill_step": "skill_step", "compose": "compose", "check": "check"}
    graph.add_conditional_edges("prepare", _after_step, routes)
    graph.add_conditional_edges("skill_step", _after_step, routes)
    graph.add_edge("compose", "check")
    graph.add_edge("check", END)
    return graph.compile()


_GRAPH: Any = None


def run_job(hooks: JobHooks, *, budget_s: float, note_chars: int = 4000) -> JobResult:
    """Run the job's steps through the graph and return what the run gave."""
    global _GRAPH
    from agents.furnacemind.graph import _ensure_langchain_debug_compat

    _ensure_langchain_debug_compat()
    if _GRAPH is None:
        _GRAPH = build_job_graph()
    state = _GRAPH.invoke(
        {"hooks": hooks, "budget_s": float(budget_s), "note_chars": int(note_chars)},
        {"recursion_limit": 64},
    )
    return state["result"]


__all__ = ["JobHooks", "JobPlan", "JobResult", "StepOutcome", "StepPlan", "build_job_graph", "cut", "run_job"]
