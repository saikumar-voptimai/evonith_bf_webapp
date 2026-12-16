"""Counting the AI work for the credits ledger (user decision 16 Dec 2026): no database here.

A piece of AI work (a chat question, a skill, a scheduled-job run, a report narrative, a commentary, a feedback check)
is one **operation**: ``with meter.operation(key, feature, ...)`` binds it to the current thread (a context variable).
While it is bound, every completed AI model call (``record_llm``, called by ``OpenRouterClient``) and every embedding
search (``record_search``, called by the search tools) is added to it; ``meter.step(label)`` labels the calls of a
scheduled job's steps. On leaving the block the operation goes to the **sink** (``services.billing`` installs it at
API and worker start), which prices it and writes it to the ledger. An operation opened inside another one is part of
the outer one (a job run's turns).

Before the work starts the sink may refuse it (``CreditsUsedUp``: the month's credits are used up). The sink never
fails the work: a write it cannot make is its own business. Without a sink (unit tests, scripts) the calls are still
counted on the operation object and nothing is written. A call made with no operation bound becomes an operation of
its own, feature ``other``.

Failed calls are not recorded: ``record_llm`` is called only with a completion.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

log = logging.getLogger(__name__)

#: The month's credits are used up (the plain message the API, the jobs and the SPA show).
USED_UP_MESSAGE = "This month's credits are used up. An administrator can add credits on the AI control page."


class CreditsUsedUp(RuntimeError):
    """New AI work refused: the month's credits are used up."""

    def __init__(self, message: str = USED_UP_MESSAGE) -> None:
        super().__init__(message)


@dataclass
class MeteredCall:
    """A completed AI model call (``meter`` llm) or an embedding search (``meter`` embedding_search)."""

    meter: str
    level: str
    at: datetime
    step: str | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    estimated: bool = False


@dataclass
class Operation:
    """A piece of AI work and its calls."""

    key: str
    feature: str
    started_at: datetime
    ref_id: str | None = None
    group_id: str | None = None
    actor: str | None = None
    actor_id: str | None = None
    level: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    calls: list[MeteredCall] = field(default_factory=list)
    step: str | None = None
    finished_at: datetime | None = None
    #: Credits after the sink priced it (None before, or without a sink).
    credits: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, call: MeteredCall) -> None:
        with self._lock:
            if call.step is None:
                call.step = self.step
            self.calls.append(call)

    @property
    def llm_calls(self) -> int:
        return sum(1 for c in self.calls if c.meter == "llm")

    @property
    def searches(self) -> int:
        return sum(1 for c in self.calls if c.meter == "embedding_search")


class Sink(Protocol):
    """What ``services.billing`` provides."""

    def allow(self, op: Operation) -> None:
        """Raise ``CreditsUsedUp`` (after recording the refusal) when the work may not start."""

    def settle(self, op: Operation) -> None:
        """Price and record the finished operation; never raises."""


_CURRENT: ContextVar[Operation | None] = ContextVar("billing_operation", default=None)
_SINK: Sink | None = None


def set_sink(sink: Sink | None) -> None:
    global _SINK
    _SINK = sink


def get_sink() -> Sink | None:
    return _SINK


def current() -> Operation | None:
    return _CURRENT.get()


def now() -> datetime:
    return datetime.now(UTC)


@contextmanager
def operation(
    key: str,
    feature: str,
    *,
    ref_id: str | None = None,
    group_id: str | None = None,
    actor: str | None = None,
    actor_id: str | None = None,
    level: str | None = None,
    detail: Mapping[str, Any] | None = None,
    check: bool = True,
) -> Iterator[Operation]:
    """Bind an operation for the block; inside another operation, yield that one (its calls belong to it).

    Raises:
        CreditsUsedUp: ``check`` and the sink refuses the work (before the block runs).
    """
    parent = _CURRENT.get()
    if parent is not None:
        yield parent
        return
    op = Operation(
        key=key,
        feature=feature,
        started_at=now(),
        ref_id=ref_id,
        group_id=group_id,
        actor=actor,
        actor_id=actor_id,
        level=level,
        detail=dict(detail or {}),
    )
    sink = _SINK
    if check and sink is not None:
        sink.allow(op)
    token = _CURRENT.set(op)
    try:
        yield op
    finally:
        _CURRENT.reset(token)
        op.finished_at = now()
        _settle(op)


@contextmanager
def step(label: str | None) -> Iterator[None]:
    """Label the calls of the block (a scheduled job's skill step) on the bound operation."""
    op = _CURRENT.get()
    if op is None:
        yield
        return
    before = op.step
    op.step = label
    try:
        yield
    finally:
        op.step = before


def _settle(op: Operation) -> None:
    sink = _SINK
    if sink is None:
        return
    try:
        sink.settle(op)
    except Exception:  # noqa: BLE001 - the credits must never fail the AI work
        log.exception("billing: operation %s not recorded", op.key)


def _field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _tokens(usage: Any, *names: str) -> int | None:
    for name in names:
        value = _field(usage, name)
        if isinstance(value, (int, float)) and value >= 0:
            return int(value)
    return None


def _record(call: MeteredCall) -> None:
    op = _CURRENT.get()
    if op is not None:
        op.add(call)
        return
    # A call outside any operation: an operation of its own (feature ``other``).
    single = Operation(key=f"other:{uuid.uuid4().hex}", feature="other", started_at=call.at, level=call.level)
    single.add(call)
    single.finished_at = now()
    _settle(single)


def record_llm(
    *,
    level: str | None,
    model: str | None,
    usage: Any = None,
    input_chars: int = 0,
    output_chars: int = 0,
) -> None:
    """A completed AI model call. ``usage`` is the provider's count (``prompt_tokens`` / ``completion_tokens``, or
    ``input_tokens`` / ``output_tokens``); without it the tokens are estimated as characters / 4."""
    try:
        tokens_in = _tokens(usage, "prompt_tokens", "input_tokens")
        tokens_out = _tokens(usage, "completion_tokens", "output_tokens")
        estimated = tokens_in is None or tokens_out is None
        if tokens_in is None:
            tokens_in = max(0, int(input_chars) // 4)
        if tokens_out is None:
            tokens_out = max(0, int(output_chars) // 4)
        _record(
            MeteredCall(
                meter="llm",
                level=level if level in ("Low", "Medium", "High") else "Medium",
                at=now(),
                model=model,
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                estimated=estimated,
            )
        )
    except Exception:  # noqa: BLE001 - never fail the call
        log.exception("billing: model call not counted")


def record_search(kind: str, *, tokens: int | None = None) -> None:
    """A completed embedding search (``kind``: knowledge_docs, shift_history); ``tokens`` when the provider gave
    them."""
    try:
        _record(
            MeteredCall(
                meter="embedding_search",
                level="any",
                at=now(),
                model=kind,
                input_tokens=int(tokens or 0),
                estimated=tokens is None,
            )
        )
    except Exception:  # noqa: BLE001 - never fail the search
        log.exception("billing: search not counted")


def text_chars(messages: Any) -> int:
    """Characters of the text of chat messages (for an estimate when the provider gives no count)."""
    total = 0
    for message in messages or []:
        content = _field(message, "content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                text = _field(part, "text")
                if isinstance(text, str):
                    total += len(text)
    return total
