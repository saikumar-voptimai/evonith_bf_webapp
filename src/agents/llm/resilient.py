"""A chat client that does not give up at the first busy provider (scheduled FurnaceMind jobs).

``ResilientChat`` wraps the turn's ``OpenRouterClient``. Each model call is tried ``tries`` times while the failure is
one that passes (``errors.is_retryable``: rate limit, timeout, connection, 5xx, an answer without choices), waiting
``backoff_s`` between the tries; then, or at once for a refusal that waiting does not change, the fallback model gets
the call (once per client: the calls after it stay on the fallback). A refused key (401-403) is raised as it is.

Retrying a single call keeps the tools that already ran: a turn's earlier calls and their results stay in the
messages. The wrapper offers no streamed call, so the agent graph uses the plain one (a retried stream would repeat
its tokens). Nobody reads a job while it runs, so nothing is lost.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

from agents.llm.errors import check_completion, is_auth_error, is_retryable

log = logging.getLogger(__name__)


class ResilientChat:
    """``primary`` with retries and one fallback; the attributes the turn reads come from the client in use."""

    def __init__(
        self,
        primary: Any,
        *,
        fallback: Callable[[], Any] | None = None,
        fallback_label: str | None = None,
        tries: int = 3,
        backoff_s: Sequence[float] = (20.0, 60.0),
        sleep: Callable[[float], None] = time.sleep,
        on_event: Callable[[str, str], None] | None = None,
    ) -> None:
        self.active = primary
        self.primary = primary
        self._fallback = fallback
        self.fallback_label = fallback_label
        self.tries = max(1, int(tries))
        self.backoff_s = [float(s) for s in backoff_s] or [0.0]
        self._sleep = sleep
        self._on_event = on_event or (lambda kind, text: None)
        #: Calls tried again (all clients).
        self.retries = 0
        #: Label of the fallback once it answered a call; None while the job's model does.
        self.fallback_used: str | None = None
        #: Failures seen, newest last ("RateLimitError: ...").
        self.failures: list[str] = []

    # ---------------------------------------------------------------------------------------------------- calls

    def chat_completions(self, **kwargs: Any) -> Any:
        return self._call(kwargs)

    def _try(self, client: Any, kwargs: dict[str, Any]) -> Any:
        last: BaseException | None = None
        for attempt in range(self.tries):
            try:
                return check_completion(client.chat_completions(**kwargs))
            except Exception as exc:
                self.failures.append(f"{type(exc).__name__}: {exc}"[:300])
                if not is_retryable(exc):
                    raise
                last = exc
                if attempt + 1 < self.tries:
                    pause = self.backoff_s[min(attempt, len(self.backoff_s) - 1)]
                    self.retries += 1
                    self._on_event("retry", f"model busy ({type(exc).__name__}); trying again in {pause:.0f} s")
                    log.info("model call failed (%s), retry %d in %.0f s", exc, attempt + 1, pause)
                    self._sleep(pause)
        assert last is not None
        raise last

    def _call(self, kwargs: dict[str, Any]) -> Any:
        try:
            return self._try(self.active, kwargs)
        except Exception as exc:
            if self._fallback is None or self.active is not self.primary or is_auth_error(exc):
                raise
            try:
                fallback = self._fallback()
            except Exception:  # noqa: BLE001 - no fallback client: the first failure stands
                raise exc from None
            if getattr(fallback, "model", object()) == getattr(self.primary, "model", None):
                raise exc  # the fallback is the same model: nothing new to try
            self.active = fallback
            self.fallback_used = self.fallback_label or str(getattr(fallback, "model", "fallback"))
            self._on_event("fallback", f"{type(exc).__name__} on the job's model; answering with {self.fallback_used}")
            log.warning("model call failed after retries (%s); falling back to %s", exc, self.fallback_used)
            return self._try(fallback, kwargs)

    # ------------------------------------------------------------------------------------- the client in use

    @property
    def model(self) -> Any:
        return getattr(self.active, "model", None)

    @property
    def last_error(self) -> Any:
        return getattr(self.active, "last_error", None)

    def record_failure(self, exc: Exception) -> None:
        record = getattr(self.active, "record_failure", None)
        if callable(record):
            record(exc)

    def unavailable_message(self) -> str:
        message = getattr(self.active, "unavailable_message", None)
        return message() if callable(message) else "The model is not available."

    def usage_metadata(self) -> dict[str, Any]:
        usage = getattr(self.active, "usage_metadata", None)
        meta = dict(usage()) if callable(usage) else {}
        meta["retries"] = self.retries
        if self.fallback_used:
            meta["fallback_used"] = self.fallback_used
        return meta


__all__ = ["ResilientChat"]
