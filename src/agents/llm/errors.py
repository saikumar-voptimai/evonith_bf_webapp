"""Which model-call failures are worth another try (scheduled FurnaceMind jobs, ``agents.llm.resilient``).

A call is tried again when the provider was busy or the network failed on the way: a rate limit (429), a timeout, a
lost connection, a server error (5xx), or an answer with no choices (OpenRouter sends ``{"error": ...}`` with status
200 when the provider behind it fails). A request the provider refuses for what it is (400 bad request, 401 key, 403,
404 model, 422) is not: the same request would be refused again.
"""

from __future__ import annotations

import re

#: Words of a failure the SDK did not type (an OpenRouter error body, a proxy page) that mark it as passing.
_PASSING = re.compile(
    r"\b(429|500|502|503|504|529)\b|rate.?limit|too many requests|overloaded|temporarily|timed? ?out|timeout"
    r"|connection (?:reset|aborted|refused|error)|provider returned error|busy",
    re.I,
)
#: Status codes that never pass by waiting.
_FINAL_STATUS = frozenset({400, 401, 402, 403, 404, 413, 422})


class EmptyCompletion(RuntimeError):
    """The provider answered without a choice (an error body with status 200)."""


def status_of(exc: BaseException) -> int | None:
    """The HTTP status of an SDK error, if it carries one."""
    for name in ("status_code", "status", "http_status"):
        value = getattr(exc, name, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def is_auth_error(exc: BaseException) -> bool:
    """The key or the account was refused (401, 402, 403): no other model of the same account helps either."""
    return status_of(exc) in (401, 402, 403)


def is_retryable(exc: BaseException) -> bool:
    """Whether the same call may succeed when tried again after a pause."""
    if isinstance(exc, EmptyCompletion | TimeoutError | ConnectionError):
        return True
    try:
        import openai
    except ImportError:  # pragma: no cover - the SDK is a dependency
        openai = None  # type: ignore[assignment]
    if openai is not None:
        if isinstance(exc, openai.RateLimitError | openai.APITimeoutError | openai.APIConnectionError):
            return True
        if isinstance(exc, openai.InternalServerError):
            return True
    status = status_of(exc)
    if status is not None:
        if status == 429 or status >= 500:
            return True
        if status in _FINAL_STATUS:
            return False
    return bool(_PASSING.search(f"{type(exc).__name__}: {exc}"))


def check_completion(completion: object) -> object:
    """``completion`` when it holds a choice, else ``EmptyCompletion``."""
    choices = getattr(completion, "choices", None)
    if not choices:
        error = getattr(completion, "error", None)
        raise EmptyCompletion(f"the provider returned no answer{f': {error}' if error else ''}")
    return completion


__all__ = ["EmptyCompletion", "check_completion", "is_auth_error", "is_retryable", "status_of"]
