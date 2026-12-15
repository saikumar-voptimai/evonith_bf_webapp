"""What the app shows of its language models (user decision 15 Dec 2026): the reasoning profile, never a model id.

The stored keys stay ``Low`` / ``Medium`` / ``High`` (conversations, jobs, the settings'
``llm.openrouter.reasoning_profiles``); people read ``Fast``, ``Medium`` and ``High reasoning`` (``LEVEL_LABELS``, the
same as the SPA's ``REASONING_LABELS`` in ``frontend/src/lib/furnacemind/furnacemind.ts``, kept equal by
``tests/test_services_model_names.py``).

The views leave the model ids out (FurnaceMind messages, scheduled jobs and their runs, the optimiser commentary, the
shift reports' narrative); ``hide`` / ``hide_bytes`` replace any configured model id that is still in a text (a
provider's error, a job record, an answer) by its profile's label, and ``api.redaction.ResponseRedaction`` applies
``hide_bytes`` to every ``/api`` response, so no model id leaves the twin-api. Ids are matched with or without their
provider (``openai/gpt-x`` and ``gpt-x``) and with a dated or tagged suffix (``gpt-x-2026-03-01``, ``gpt-x:free``).
A configured model that is no profile's (``OPENROUTER_MODEL``, ``OPENAI_MODEL``, the memory model) reads ``AI model``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

log = logging.getLogger(__name__)

#: Reasoning profile -> what the app calls it.
LEVEL_LABELS: dict[str, str] = {"Low": "Fast", "Medium": "Medium", "High": "High reasoning"}
#: A configured model that is no reasoning profile's.
OTHER_LABEL = "AI model"
#: Keys of a turn's usage record that name a model or its settings (left out of a message's ``meta``).
MODEL_KEYS = frozenset({"model", "primary_model", "actual_model", "reasoning_effort"})


def level_label(level: str | None) -> str | None:
    """``Low`` -> ``Fast``, ``Medium`` -> ``Medium``, ``High`` -> ``High reasoning``; another value as it is."""
    if level is None:
        return None
    return LEVEL_LABELS.get(level, level)


def _configured() -> list[tuple[str, str]]:
    """(model id, label) of the configured models: the reasoning profiles first, then the other models."""
    try:
        from utils.settings import settings

        llm = settings.llm
    except Exception:  # noqa: BLE001 - settings not configured: nothing to name
        log.debug("settings not loaded: no model ids to hide", exc_info=True)
        return []
    pairs: list[tuple[str, str]] = []
    profiles: Mapping[str, Any] = dict(getattr(llm.openrouter, "reasoning_profiles", None) or {})
    for level, profile in profiles.items():
        name = getattr(profile, "model_name", None)
        if name:
            pairs.append((str(name), LEVEL_LABELS.get(level, level)))
    others = [
        getattr(llm.openrouter, "model_name", None),
        getattr(llm.openrouter, "memory_compression_model_name", None),
        getattr(getattr(llm, "openai", None), "model_name", None),
        getattr(getattr(settings, "semantic_memory", None), "llm_model", None),
    ]
    pairs.extend((str(name), OTHER_LABEL) for name in others if name)
    return pairs


def _bare(model_id: str) -> str:
    """``openai/gpt-x-2025-08-07:free`` -> ``gpt-x``: no provider, tag or date (the pattern takes them back)."""
    name = model_id.strip().rsplit("/", 1)[-1].split(":", 1)[0]
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", name)


def _pattern(bare: str) -> str:
    """``gpt-x`` -> any provider or none, the bare name, an optional dated or tagged suffix."""
    return r"(?<![\w.\-])(?:[\w.\-]+/)?" + re.escape(bare) + r"(?:[-:@][\w.\-]*\w)?(?!\w)"


@lru_cache(maxsize=1)
def _rules() -> tuple[tuple[re.Pattern[str], re.Pattern[bytes], str, bytes], ...]:
    seen: dict[str, str] = {}
    for model_id, label in _configured():
        bare = _bare(model_id)
        if len(bare) < 4:
            continue
        seen.setdefault(bare, label)  # a profile's label wins over "AI model" for the same model
    rules = []
    for bare, label in sorted(seen.items(), key=lambda kv: -len(kv[0])):  # the longest name first
        text = _pattern(bare)
        rules.append((re.compile(text), re.compile(text.encode("ascii")), label, bare.encode("ascii")))
    return tuple(rules)


def reload() -> None:
    """Read the configured models again (tests; a process reads them once)."""
    _rules.cache_clear()


def hide(text: str | None) -> str | None:
    """``text`` with every configured model id replaced by its profile's label."""
    if not text:
        return text
    for pattern, _raw, label, _bare in _rules():
        text = pattern.sub(label, text)
    return text


def hide_bytes(raw: bytes) -> bytes:
    """``hide`` on an encoded body (JSON, text, an event); untouched when it names no configured model."""
    for _pattern_text, pattern, label, bare in _rules():
        if bare in raw:  # a fast scan first: most bodies name no model
            raw = pattern.sub(label.encode("utf-8"), raw)
    return raw


def visible_meta(meta: Mapping[str, Any] | None) -> dict[str, Any]:
    """A message's ``meta`` without the model, its settings and the model's name in an error."""
    out = {k: v for k, v in dict(meta or {}).items() if k not in MODEL_KEYS}
    if isinstance(out.get("model_error"), str):
        out["model_error"] = hide(out["model_error"])
    return out


__all__ = ["LEVEL_LABELS", "MODEL_KEYS", "OTHER_LABEL", "hide", "hide_bytes", "level_label", "reload", "visible_meta"]
