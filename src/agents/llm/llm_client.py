"""LLM inference clients for BF2 FurnaceMind and AI Copilot features.

Provides two concrete client classes:

* :class:`OpenRouterClient` – used by the FurnaceMind agent; routes all
  traffic through OpenRouter so model switches are config-only changes.
* :class:`OpenAIClient` – used by AI Copilot and V-OptimAIse; calls the
  OpenAI Chat Completions (or Responses) API directly.

Use :func:`get_llm_client` to obtain the default client.
"""

# FurnaceMind/llm/llm.py
# Purpose: LLM inference clients (text generation only)

from __future__ import annotations

import io as _io
import logging
import os as _os
from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import Any, List, Literal, Optional

from openai import OpenAI

from agents.llm import meter
from utils import demo
from utils.settings import normalize_openrouter_reasoning_level, settings

Provider = Literal["openrouter", "openai"]
ApiMode = Literal["responses", "chat_completions"]


def messages_for_model(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages as the model reads them. In demo mode (``BF_DEMO=1``) every text has the plant, site, supplier
    and mine names and the ids built from them replaced (``utils.demo.redact_for_model``), so no answer, commentary
    or narrative can repeat one; otherwise unchanged."""
    if not demo.enabled():
        return messages
    out: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            message = {**message, "content": demo.redact_for_model(content)}
        elif isinstance(content, list):
            parts = [
                {**part, "text": demo.redact_for_model(part["text"])}
                if isinstance(part, dict) and isinstance(part.get("text"), str)
                else part
                for part in content
            ]
            message = {**message, "content": parts}
        out.append(message)
    return out


def tools_for_model(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The tool schemas as the model reads them. In demo mode every ``description`` has the names replaced, as the
    messages (``messages_for_model``); tool names, parameter names and enum values stay, since the model's calls are
    dispatched by them. Otherwise unchanged."""
    if not demo.enabled():
        return tools

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                k: demo.redact_text(v) if k == "description" and isinstance(v, str) else walk(v)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [walk(v) for v in value]
        return value

    return walk(tools)


def _field(obj: Any, name: str) -> Any:
    """Read ``name`` from an SDK object or a dictionary (stream chunks in tests)."""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _output_chars(completion: Any) -> int:
    """Characters the model wrote (text and tool-call arguments), for an estimate when no token count came."""
    try:
        message = completion.choices[0].message
    except (AttributeError, IndexError, TypeError):
        return 0
    total = len(_field(message, "content") or "")
    for call in _field(message, "tool_calls") or []:
        function = _field(call, "function")
        total += len(_field(function, "arguments") or "") + len(_field(function, "name") or "")
    return total


def assemble_stream(
    chunks: Iterable[Any],
    *,
    on_token: Callable[[str], None] | None = None,
    default_model: str | None = None,
) -> Any:
    """Assemble streamed Chat Completions chunks into a completion-shaped object.

    Content deltas are joined (and passed to ``on_token`` as they arrive);
    tool-call deltas are merged by their ``index`` (id and name from the first
    delta that carries them, arguments concatenated). The result has the shape
    the agent graph reads from a non-streamed completion:
    ``result.model`` and ``result.choices[0].message.content / .tool_calls``
    (tool calls as OpenAI-compatible dictionaries, in index order).

    Args:
        chunks: Stream returned by ``chat.completions.create(stream=True)``.
        on_token: Called with every non-empty content delta.
        default_model: Model reported when no chunk names one.

    Returns:
        A ``SimpleNamespace`` completion with one choice.
    """
    content: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    model: str | None = None
    finish_reason: str | None = None
    usage: Any = None
    for chunk in chunks:
        model = _field(chunk, "model") or model
        # The last chunk of a stream asked with ``stream_options.include_usage`` has no choices and the token counts.
        usage = _field(chunk, "usage") or usage
        choices = _field(chunk, "choices") or []
        if not choices:
            continue
        choice = choices[0]
        finish_reason = _field(choice, "finish_reason") or finish_reason
        delta = _field(choice, "delta")
        if delta is None:
            continue
        text = _field(delta, "content")
        if text:
            content.append(text)
            if on_token is not None:
                on_token(text)
        for tool_call in _field(delta, "tool_calls") or []:
            index = _field(tool_call, "index")
            slot = calls.setdefault(
                len(calls) if index is None else int(index),
                {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
            )
            slot["id"] = slot["id"] or _field(tool_call, "id")
            function = _field(tool_call, "function")
            if function is not None:
                slot["function"]["name"] = slot["function"]["name"] or (_field(function, "name") or "")
                slot["function"]["arguments"] += _field(function, "arguments") or ""
    message = SimpleNamespace(
        role="assistant",
        content="".join(content) or None,
        tool_calls=[calls[i] for i in sorted(calls)] or None,
    )
    return SimpleNamespace(
        model=model or default_model,
        choices=[SimpleNamespace(index=0, message=message, finish_reason=finish_reason)],
        usage=usage,
    )


# OPENROUTER CLIENT
class OpenRouterClient:
    """OpenRouter chat client with optional reasoning-profile routing.

    Normal FurnaceMind chat turns resolve a user-facing reasoning level
    (``Low``, ``Medium``, or ``High``) into one configured model and optional
    OpenRouter reasoning effort. Background jobs can still pass ``model_name``
    to force a specific model and bypass the user-facing routing profiles.
    """

    _logger = logging.getLogger(__name__)

    def __init__(
        self,
        *,
        model_name: str | None = None,
        reasoning_level: str | None = None,
    ) -> None:
        """Initialize an OpenRouter chat client from application settings.

        Args:
            model_name: Optional model override for specialized LLM tasks such
                as memory compression. Overrides do not receive UI reasoning
                effort routing.
            reasoning_level: Optional user-selected reasoning level. Missing or
                invalid values resolve to the configured Medium profile.

        Raises:
            ValueError: If ``OPENROUTER_API_KEY`` is not configured.
        """
        cfg = settings.llm.openrouter
        if not cfg.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set.")

        self.client = OpenAI(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
        )

        if model_name:
            self.reasoning_level: str | None = None
            self.reasoning_effort: str | None = None
            self.model = model_name.strip()
        else:
            self.reasoning_level = normalize_openrouter_reasoning_level(
                reasoning_level or cfg.default_reasoning_level
            )
            profile = cfg.reasoning_profiles.get(self.reasoning_level)
            if profile is None:
                self.reasoning_level = "Medium"
                profile = cfg.reasoning_profiles.get("Medium")
            self.model = (profile.model_name if profile else cfg.model_name).strip()
            self.reasoning_effort = (
                str(profile.reasoning_effort).strip()
                if profile and profile.reasoning_effort
                else None
            )

        self.primary_model = self.model
        self.max_tokens = cfg.max_tokens
        self.last_actual_model: str | None = None
        self.last_error: str | None = None

        self.extra_headers = {
            "HTTP-Referer": settings.app.environment,
            "X-Title": "FurnaceMind",
        }

    def _extra_body(self) -> dict[str, Any]:
        """Build OpenRouter-only request options for reasoning effort.

        The OpenAI-compatible SDK accepts these fields through ``extra_body``.
        Reasoning effort is included only when the selected profile configures
        it.
        """
        extra_body: dict[str, Any] = {}
        if self.reasoning_effort:
            extra_body["reasoning"] = {
                "effort": self.reasoning_effort,
                "exclude": True,
            }
        return extra_body

    def _base_kwargs(
        self,
        *,
        messages: list[dict[str, Any]],
        stop: Optional[List[str]] = None,
    ) -> dict[str, Any]:
        """Return shared Chat Completions request arguments.

        Both plain text generation and tool-calling use the same model,
        messages, stop tokens, OpenRouter headers, and optional routing options.
        Keeping this in one place prevents profile handling from drifting across
        the two call paths.
        """
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages_for_model(messages),
            "stop": stop,
            "extra_headers": self.extra_headers,
        }
        extra_body = self._extra_body()
        if extra_body:
            kwargs["extra_body"] = extra_body
        return kwargs

    @staticmethod
    def _should_retry_with_max_tokens(exc: Exception) -> bool:
        """Return True only for max-completion-token compatibility failures.

        OpenRouter can surface provider-specific parameter errors for older
        OpenAI-compatible models. Those should retry the same model with
        ``max_tokens``; availability, rate-limit, and provider-busy errors
        should fail immediately so the UI can ask the operator to try another
        reasoning mode.
        """
        return "max_completion_tokens" in f"{type(exc).__name__}: {exc}".lower()

    def _record_completion(self, completion: Any, messages: list[dict[str, Any]] | None = None) -> Any:
        """Record which model actually answered an OpenRouter request.

        This method stores the returned model id and emits a structured log entry
        for audit/debugging, including the selected reasoning level and primary
        model configured for the turn. The call is counted for the credits
        ledger (``agents.llm.meter``) with the provider's token counts.
        """
        actual_model = str(getattr(completion, "model", None) or self.primary_model)
        self.last_actual_model = actual_model
        self.last_error = None
        meter.record_llm(
            level=self.reasoning_level,
            model=actual_model,
            usage=getattr(completion, "usage", None),
            input_chars=meter.text_chars(messages),
            output_chars=_output_chars(completion),
        )
        self._logger.info(
            "openrouter_completion",
            extra={
                "reasoning_level": self.reasoning_level,
                "reasoning_effort": self.reasoning_effort,
                "primary_model": self.primary_model,
                "actual_model": actual_model,
            },
        )
        return completion

    def record_failure(self, exc: Exception) -> None:
        """Record a failed OpenRouter request for chat metadata and logs.

        FurnaceMind no longer asks OpenRouter to try fallback models for a
        selected reasoning level. When the configured model is unavailable, the
        UI can call this method before showing a user-facing retry suggestion.
        """
        self.last_actual_model = None
        self.last_error = f"{type(exc).__name__}: {exc}"
        self._logger.warning(
            "openrouter_completion_failed",
            extra={
                "reasoning_level": self.reasoning_level,
                "reasoning_effort": self.reasoning_effort,
                "primary_model": self.primary_model,
                "model_error": self.last_error,
            },
        )

    def unavailable_message(self) -> str:
        """Return the operator-facing message for an unavailable model profile."""
        if self.reasoning_level:
            return (
                f"{self.reasoning_level} effort level models are busy. "
                "Please try another mode."
            )
        return "The selected model is busy. Please try another mode."

    def usage_metadata(self) -> dict[str, Any]:
        """Return SQL-friendly metadata for the completed chat turn.

        Callers persist this beside the assistant message so a conversation row
        records the selected reasoning level, primary model, actual model used
        by OpenRouter, and whether the model call completed or failed.
        """
        return {
            "reasoning_level": self.reasoning_level,
            "reasoning_effort": self.reasoning_effort,
            "primary_model": self.primary_model,
            "actual_model": None
            if self.last_error
            else self.last_actual_model or self.primary_model,
            "model_status": "failed" if self.last_error else "completed",
            "model_error": self.last_error,
        }

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        stop: Optional[List[str]] = None,
    ) -> str:
        """Generate a response from the LLM given system and user prompts.

        Tries ``max_completion_tokens`` first and retries the same model with
        ``max_tokens`` for older OpenAI-compatible models. Reasoning is sent
        only when explicitly configured for the selected profile.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs = self._base_kwargs(messages=messages, stop=stop)
        try:
            completion = self.client.chat.completions.create(
                **kwargs,
                max_completion_tokens=self.max_tokens,
            )
        except Exception as exc:
            if not self._should_retry_with_max_tokens(exc):
                raise
            # Compatibility retry for older models that only accept max_tokens.
            completion = self.client.chat.completions.create(
                **kwargs,
                max_tokens=self.max_tokens,
            )
        self._record_completion(completion, messages)
        return completion.choices[0].message.content or ""

    def chat_completions(
        self,
        *,
        messages: List[dict],
        tools: Optional[List[dict]] = None,
        tool_choice: Optional[Any] = "auto",
        stop: Optional[List[str]] = None,
    ) -> Any:
        """Call OpenRouter Chat Completions with optional tool-calling.

        Returns the raw OpenAI-compatible completion object. The client records
        the actual model returned by OpenRouter so callers can persist which
        configured model answered the turn.
        """

        kwargs = self._base_kwargs(messages=messages, stop=stop)
        if tools:
            kwargs["tools"] = tools_for_model(tools)
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice

        # Prefer max_completion_tokens (newer OpenAI-compatible APIs). Retry the
        # same model with max_tokens for older providers.
        try:
            completion = self.client.chat.completions.create(
                **kwargs,
                max_completion_tokens=self.max_tokens,
            )
        except Exception as exc:
            if not self._should_retry_with_max_tokens(exc):
                raise
            completion = self.client.chat.completions.create(
                **kwargs,
                max_tokens=self.max_tokens,
            )
        return self._record_completion(completion, messages)

    def chat_completions_stream(
        self,
        *,
        messages: List[dict],
        tools: Optional[List[dict]] = None,
        tool_choice: Optional[Any] = "auto",
        stop: Optional[List[str]] = None,
        on_token: Callable[[str], None] | None = None,
    ) -> Any:
        """Streamed variant of :meth:`chat_completions` (FurnaceMind agent service, SV-5.1).

        Sends the same request with ``stream=True``, calls ``on_token`` with
        every content delta and returns the assembled completion in the shape
        of a non-streamed one (:func:`assemble_stream`), so the agent graph
        handles both alike.
        """
        kwargs = self._base_kwargs(messages=messages, stop=stop)
        kwargs["stream"] = True
        # The token counts come in a last chunk (credits ledger).
        kwargs["stream_options"] = {"include_usage": True}
        if tools:
            kwargs["tools"] = tools_for_model(tools)
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        try:
            stream = self.client.chat.completions.create(
                **kwargs,
                max_completion_tokens=self.max_tokens,
            )
        except Exception as exc:
            if not self._should_retry_with_max_tokens(exc):
                raise
            stream = self.client.chat.completions.create(
                **kwargs,
                max_tokens=self.max_tokens,
            )
        completion = assemble_stream(stream, on_token=on_token, default_model=self.primary_model)
        return self._record_completion(completion, messages)


# OPENAI CLIENT
class OpenAIClient:
    """Wrapper around the OpenAI Chat Completions and Responses APIs.

    Supports both ``chat_completions`` and ``responses`` API modes
    (controlled by the ``OPENAI_API_MODE`` environment variable).  Contains
    robust text extraction logic for structured GPT-5-mini outputs.

    Attributes:
        model:      OpenAI model identifier (e.g. ``"gpt-4o-mini"``).
        max_tokens: Maximum tokens for each completion response.
        api_mode:   Active API mode: ``"responses"`` or ``"chat_completions"``.
    """

    def __init__(self) -> None:
        """Initialise the OpenAI client from :data:`~utils.settings.settings`.

        Raises:
            ValueError: If ``OPENAI_API_KEY`` is not set.
        """
        cfg = settings.llm.openai
        if not cfg.api_key:
            raise ValueError("OPENAI_API_KEY is not set.")

        self.client = (
            OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)
            if cfg.base_url
            else OpenAI(api_key=cfg.api_key)
        )

        self.model = cfg.model_name
        self.max_tokens = cfg.max_tokens
        self.api_mode: ApiMode = cfg.api_mode

        self.extra_headers = {
            "X-Title": "FurnaceMind",
            "HTTP-Referer": settings.app.environment,
        }

    @staticmethod
    def _extract_text_from_responses(resp: Any) -> str:
        """
        Robust extraction of text from Responses API result.
        Necessary for GPT-5-mini and other structured outputs.
        """
        # 1) SDK convenience field
        text = getattr(resp, "output_text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()

        # 2) Walk structured output
        parts: List[str] = []
        for item in getattr(resp, "output", []) or []:
            if getattr(item, "type", None) != "message":
                continue
            for c in getattr(item, "content", []) or []:
                if getattr(c, "type", None) in ("output_text", "text"):
                    t = getattr(c, "text", None)
                    if isinstance(t, str) and t:
                        parts.append(t)

        return "".join(parts).strip()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        stop: Optional[List[str]] = None,
    ) -> str:
        """Generate a response using the OpenAI Chat Completions API.

        Tries ``max_completion_tokens`` first and falls back to ``max_tokens``
        for compatibility with older models.

        Args:
            system_prompt: Instruction/persona prompt for the assistant.
            user_prompt:   User message to respond to.
            stop:          Optional list of stop sequences.

        Returns:
            The assistant’s response text, or an empty string on failure.
        """
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_completion_tokens=self.max_tokens,
                stop=stop,
                extra_headers=self.extra_headers,
            )
        except Exception:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=self.max_tokens,
                stop=stop,
                extra_headers=self.extra_headers,
            )

        return completion.choices[0].message.content or ""

    def generate_with_tools(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str = "auto",
    ) -> object:
        """
        Chat completion with optional tool definitions.
        Returns the raw ChatCompletion response message object
        (which may contain tool_calls).
        """
        kwargs = dict(
            model=self.model,
            messages=messages,
            extra_headers=self.extra_headers,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        try:
            kwargs["max_completion_tokens"] = self.max_tokens
            completion = self.client.chat.completions.create(**kwargs)
        except Exception:
            kwargs.pop("max_completion_tokens", None)
            kwargs["max_tokens"] = self.max_tokens
            completion = self.client.chat.completions.create(**kwargs)

        return completion.choices[0].message


# CLIENT SELECTION
def get_llm_client(prefer: Optional[Provider] = None):
    """Return the configured LLM client.

    FurnaceMind is intentionally routed through OpenRouter to make model switching
    a config-only change and avoid provider/endpoint mismatches.
    """

    _ = prefer  # kept for backward compatibility; intentionally unused
    return OpenRouterClient()


# ==========================================================
# 🔹 OPENAI RESPONSES API — code_interpreter helper
# ==========================================================

OPENAI_MODEL: str = _os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def call_llm(
    system_prompt: str,
    user_prompt: str,
    files: list[tuple[str, bytes]] | None = None,
) -> str:
    """Send prompts to the OpenAI Responses API with optional file attachments.

    Uses the ``code_interpreter`` tool for data-heavy analysis tasks.  This is
    the single entry point for AI Copilot page interactions — no other module
    should instantiate a raw OpenAI client for this purpose.

    Parameters
    ----------
    system_prompt:  LLM persona / task framing.
    user_prompt:    The main user message (may contain pre-computed data).
    files:          Optional list of ``(filename, bytes)`` tuples to upload
                    and attach to the code_interpreter tool.

    Returns
    -------
    str  The model's text response, or an error message string.
    """
    api_key = _os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        return "⚠️ OPENAI_API_KEY not set."

    client = OpenAI(api_key=api_key)
    file_ids: list[str] = []

    if files:
        for fname, fbytes in files:
            try:
                up = client.files.create(
                    file=(fname, _io.BytesIO(fbytes)), purpose="assistants"
                )
                file_ids.append(up.id)
            except Exception:
                pass  # skip failed uploads; proceed without that file

    req: dict = {
        "model": OPENAI_MODEL,
        "input": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
    }

    if file_ids:
        req["attachments"] = [
            {"file_id": fid, "tools": [{"type": "code_interpreter"}]}
            for fid in file_ids
        ]
        req["tool_resources"] = {"code_interpreter": {"file_ids": file_ids}}

    try:
        response = client.responses.create(**req)
        text = getattr(response, "output_text", None)
        if text:
            return text
        return "⚠️ LLM returned no output_text."
    except Exception as err:
        return f"LLM call failed: {err}"
