"""The run of a scheduled FurnaceMind job (``agents.furnacemind.job_graph``) on scripted hooks, and the model-call
reliability under it (``agents.llm.errors``, ``agents.llm.resilient``): which failures are tried again, the pauses,
the fallback model, and the order, budget and states of a run."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from agents.furnacemind.job_graph import JobPlan, StepOutcome, StepPlan, cut, run_job
from agents.llm.errors import EmptyCompletion, is_retryable
from agents.llm.resilient import ResilientChat


def _status_error(cls: type[openai.APIStatusError], code: int) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return cls("failed", response=httpx.Response(code, request=request), body=None)


@pytest.mark.parametrize(
    ("exc", "retry"),
    [
        (_status_error(openai.RateLimitError, 429), True),
        (_status_error(openai.InternalServerError, 503), True),
        (openai.APITimeoutError(request=httpx.Request("POST", "https://x")), True),
        (openai.APIConnectionError(request=httpx.Request("POST", "https://x")), True),
        (EmptyCompletion("no choices"), True),
        (TimeoutError("read"), True),
        (RuntimeError("Error code: 502 - Provider returned error"), True),
        (_status_error(openai.BadRequestError, 400), False),
        (_status_error(openai.AuthenticationError, 401), False),
        (_status_error(openai.NotFoundError, 404), False),
        (ValueError("bad arguments"), False),
    ],
)
def test_which_failures_are_tried_again(exc: BaseException, retry: bool) -> None:
    assert is_retryable(exc) is retry


def _completion(text: str = "ok") -> Any:
    return SimpleNamespace(model="m", choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None))])


class Client:
    def __init__(self, model: str, outcomes: list[Any]) -> None:
        self.model, self.outcomes, self.calls = model, list(outcomes), 0

    def chat_completions(self, **kwargs: Any) -> Any:
        self.calls += 1
        outcome = self.outcomes.pop(0) if self.outcomes else _completion()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def usage_metadata(self) -> dict[str, Any]:
        return {"actual_model": self.model}


def test_a_busy_call_waits_and_is_tried_again() -> None:
    pauses: list[float] = []
    primary = Client("a", [RuntimeError("429 rate limit"), SimpleNamespace(choices=[], error="upstream")])
    chat = ResilientChat(primary, tries=3, backoff_s=(20, 60), sleep=pauses.append)
    assert chat.chat_completions(messages=[]).choices[0].message.content == "ok"
    assert (primary.calls, pauses, chat.retries, chat.fallback_used) == (3, [20.0, 60.0], 2, None)
    assert chat.usage_metadata() == {"actual_model": "a", "retries": 2}


def test_after_the_tries_the_fallback_answers_and_stays() -> None:
    primary = Client("a", [RuntimeError("503")] * 3)
    fallback = Client("b", [])
    events: list[str] = []
    chat = ResilientChat(
        primary,
        fallback=lambda: fallback,
        fallback_label="Low",
        tries=3,
        backoff_s=(0,),
        sleep=lambda s: None,
        on_event=lambda kind, text: events.append(kind),
    )
    chat.chat_completions(messages=[])
    chat.chat_completions(messages=[])  # the next call goes to the fallback at once
    assert (primary.calls, fallback.calls, chat.fallback_used, chat.model) == (3, 2, "Low", "b")
    assert events == ["retry", "retry", "fallback"]
    assert chat.usage_metadata()["fallback_used"] == "Low"


def test_a_refusal_goes_to_the_fallback_at_once_but_a_refused_key_does_not() -> None:
    bad = Client("a", [_status_error(openai.NotFoundError, 404)])
    chat = ResilientChat(bad, fallback=lambda: Client("b", []), fallback_label="Low", sleep=lambda s: None)
    chat.chat_completions(messages=[])
    assert (bad.calls, chat.retries, chat.fallback_used) == (1, 0, "Low")
    key = Client("a", [_status_error(openai.AuthenticationError, 401)])
    chat = ResilientChat(key, fallback=lambda: Client("b", []), sleep=lambda s: None)
    with pytest.raises(openai.AuthenticationError):
        chat.chat_completions(messages=[])


def test_a_fallback_of_the_same_model_is_not_tried() -> None:
    primary = Client("a", [RuntimeError("busy")] * 2)
    same = Client("a", [])
    chat = ResilientChat(primary, fallback=lambda: same, tries=2, backoff_s=(0,), sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="busy"):
        chat.chat_completions(messages=[])
    assert same.calls == 0 and chat.fallback_used is None


def test_the_wrapper_offers_no_stream() -> None:
    chat = ResilientChat(Client("a", []))
    assert getattr(chat, "chat_completions_stream", None) is None  # the graph then makes plain calls


# ------------------------------------------------------------------------------------------------------ the graph


class Hooks:
    def __init__(self, steps: list[StepPlan], *, compose: bool, fail: set[str] = frozenset(), clock: list[float]):
        self.plan = JobPlan(steps=steps, compose=compose)
        self.fail, self.clock = fail, clock
        self.ran: list[str] = []
        self.notes: list[tuple[str, str]] | None = None

    def prepare(self) -> JobPlan:
        return self.plan

    def run_skill(self, index: int, step: StepPlan, total: int) -> StepOutcome:
        self.ran.append(step.slug)
        self.clock[0] += 100
        if step.slug in self.fail:
            raise RuntimeError(f"{step.slug} broke")
        return StepOutcome(status="complete", text=f"note of {step.name} " + "x" * 50, tool_calls=1)

    def run_compose(self, notes):  # noqa: ANN001
        self.notes = list(notes)
        if "compose" in self.fail:
            return StepOutcome(status="failed", error="model busy")
        return StepOutcome(status="complete", text="the answer")

    def elapsed(self) -> float:
        return self.clock[0]


def steps(*slugs: str) -> list[StepPlan]:
    return [StepPlan(slug=s, name=s.title(), version=1) for s in slugs]


def test_skills_run_in_order_and_the_answer_is_composed_from_their_notes() -> None:
    hooks = Hooks(steps("a", "b"), compose=True, clock=[0.0])
    result = run_job(hooks, budget_s=1000, note_chars=20)
    assert (result.status, result.answer, hooks.ran) == ("complete", "the answer", ["a", "b"])
    assert hooks.notes == [("A", "note of A …"), ("B", "note of B …")]  # cut at a whole word


def test_one_skill_without_instruction_answers_with_its_note() -> None:
    result = run_job(Hooks(steps("a"), compose=False, clock=[0.0]), budget_s=1000)
    assert result.status == "complete" and result.answer.startswith("note of A") and result.compose is None


def test_a_failing_step_and_a_failing_compose_leave_a_partial_run() -> None:
    hooks = Hooks(steps("a", "b"), compose=True, fail={"a", "compose"}, clock=[0.0])
    result = run_job(hooks, budget_s=1000)
    assert result.status == "partial" and result.answer.startswith("### B\n\nnote of B")
    assert result.errors == ["A: RuntimeError: a broke", "Composing the answer: model busy"]
    unresolved = StepPlan(slug="gone", name="gone", version=None, error="The library has no published version.")
    result = run_job(Hooks([unresolved], compose=False, clock=[0.0]), budget_s=1000)
    assert result.status == "failed" and result.answer == ""


def test_steps_past_the_budget_are_skipped() -> None:
    hooks = Hooks(steps("a", "b", "c"), compose=True, clock=[0.0])
    result = run_job(hooks, budget_s=150)  # each step takes 100 s
    assert hooks.ran == ["a", "b"]
    assert [o.status for _p, o in result.steps] == ["complete", "complete", "skipped"]
    assert result.status == "partial" and result.answer == "the answer"


def test_cut_keeps_whole_words() -> None:
    assert cut("one two three", 9) == "one two …" and cut("short", 9) == "short"
