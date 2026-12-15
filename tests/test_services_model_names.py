"""No model id leaves the twin-api (user decision 15 Dec 2026): the reasoning profiles read Fast, Medium and High
reasoning, the views carry no model id and every ``/api`` body has the configured ids replaced."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.testclient import TestClient

from services import model_names

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    ("google/gemma-9b-it", "Fast"),
    ("openai/gpt-x-nano", "Medium"),
    ("google/gemini-x-flash-lite-preview", "High reasoning"),
    ("vendor/chat-x:nitro", model_names.OTHER_LABEL),
    ("openai/gpt-x-nano", model_names.OTHER_LABEL),  # also a profile's: the profile's label wins
]


@pytest.fixture()
def models(monkeypatch):
    monkeypatch.setattr(model_names, "_configured", lambda: list(MODELS))
    model_names.reload()
    yield
    model_names.reload()


def test_the_levels_read_fast_medium_and_high_reasoning_as_in_the_spa():
    assert [model_names.level_label(k) for k in ("Low", "Medium", "High")] == ["Fast", "Medium", "High reasoning"]
    assert model_names.level_label("Other") == "Other" and model_names.level_label(None) is None
    text = (ROOT / "frontend/src/lib/furnacemind/furnacemind.ts").read_text(encoding="utf-8")
    block = re.search(r"REASONING_LABELS: Record<ReasoningLevel, string> = \{(.*?)\};", text, re.S)
    assert block, "REASONING_LABELS not found in furnacemind.ts"
    spa = dict(re.findall(r"(\w+): '([^']*)'", block.group(1)))
    assert spa == model_names.LEVEL_LABELS


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("No endpoints found for openai/gpt-x-nano.", "No endpoints found for Medium."),
        ("429 from gpt-x-nano-2026-03-01 (retry)", "429 from Medium (retry)"),
        ("tried google/gemma-9b-it:free then gemini-x-flash-lite-preview", "tried Fast then High reasoning"),
        ("routed to vendor/chat-x:nitro", f"routed to {model_names.OTHER_LABEL}"),
        ("a path/openai/gpt-x-nano", "a path/Medium"),
        ("gpt-x-nanox and xgpt-x-nano stay", "gpt-x-nanox and xgpt-x-nano stay"),
        ("no model here", "no model here"),
    ],
)
def test_hide_replaces_the_configured_models(models, text, expected):
    assert model_names.hide(text) == expected
    assert model_names.hide_bytes(text.encode()) == expected.encode()


def test_a_body_without_a_model_is_left_as_it_is(models):
    body = b'{"value": 1}'
    assert model_names.hide_bytes(body) is body
    assert model_names.hide(None) is None and model_names.hide("") == ""


def test_a_message_meta_keeps_no_model(models):
    meta = {
        "reasoning_level": "Medium",
        "reasoning_effort": "low",
        "primary_model": "openai/gpt-x-nano",
        "actual_model": "openai/gpt-x-nano",
        "model_status": "failed",
        "model_error": "429 from openai/gpt-x-nano",
        "tool_calls": 2,
    }
    assert model_names.visible_meta(meta) == {
        "reasoning_level": "Medium",
        "model_status": "failed",
        "model_error": "429 from Medium",
        "tool_calls": 2,
    }


def test_the_chat_message_view_names_no_model(models):
    from datetime import UTC, datetime

    from services.furnacemind import message_view

    row = SimpleNamespace(
        seq=2,
        role="assistant",
        content="Answer",
        parts=[],
        status="complete",
        model="openai/gpt-x-nano",
        created_at=datetime(2026, 12, 15, tzinfo=UTC),
        meta={"reasoning_level": "Medium", "actual_model": "openai/gpt-x-nano", "duration_s": 3.1},
    )
    view = message_view(row).model_dump(mode="json")
    assert "model" not in view and view["meta"] == {"reasoning_level": "Medium", "duration_s": 3.1}


def test_the_job_form_offers_profiles_by_their_labels():
    from services import fm_tasks

    options = [o.model_dump() for o in fm_tasks.model_options()]
    assert options == [
        {"key": "Low", "label": "Fast", "recommended": False},
        {"key": "Medium", "label": "Medium", "recommended": True},
        {"key": "High", "label": "High reasoning", "recommended": False},
    ]
    assert "model" not in fm_tasks.TaskView.model_fields and "model" not in fm_tasks.TaskRunView.model_fields
    assert "model" not in fm_tasks.RunStep.model_fields


def test_a_stored_run_shows_no_model(models):
    from datetime import UTC, datetime

    from services import fm_tasks

    row = SimpleNamespace(
        id=1,
        task_id="00000000-0000-0000-0000-000000000001",
        trigger="schedule",
        requested_by="scheduler",
        scheduled_for=None,
        created_at=datetime(2026, 12, 15, tzinfo=UTC),
        started_at=None,
        finished_at=None,
        status="partial",
        conversation_id=None,
        job_id=None,
        summary="",
        error="The model did not answer: 503 from openai/gpt-x-nano",
        meta={  # a run of before 15 Dec 2026 stored the model of the run and of each step
            "model": "openai/gpt-x-nano",
            "steps": [
                {
                    "kind": "skill",
                    "name": "Shift Pulse",
                    "status": "failed",
                    "model": "openai/gpt-x-nano",
                    "error": "429 from google/gemma-9b-it",
                    "fallback_used": "Low",
                },
            ],
        },
    )
    view = fm_tasks.run_view(row).model_dump_json()
    assert "gpt-x" not in view and "gemma" not in view
    assert "503 from Medium" in view and "429 from Fast" in view


@pytest.fixture()
def client(models, monkeypatch):
    monkeypatch.delenv("BF_DEMO", raising=False)
    from api.main import create_app
    from api.settings import ApiSettings

    app = create_app(ApiSettings(static_dir=None))

    @app.get("/api/_test/json")
    def as_json() -> dict:
        return {"error": "503 from openai/gpt-x-nano", "id": "keep"}

    @app.get("/api/_test/text")
    def as_text() -> PlainTextResponse:
        return PlainTextResponse("model: google/gemma-9b-it\n", media_type="text/markdown")

    @app.get("/api/_test/sse")
    def as_sse() -> StreamingResponse:
        def events():
            yield b'event: error\ndata: {"message": "429 from openai/gpt-'  # an event split over two chunks
            yield b'x-nano"}\n\nevent: done\ndata: {}\n\n'

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/api/_test/missing")
    def missing() -> dict:
        from api.errors import ApiError

        raise ApiError(502, "The model gemini-x-flash-lite-preview did not answer.")

    return TestClient(app, raise_server_exceptions=False)


def test_no_api_response_names_a_model(client):
    r = client.get("/api/_test/json")
    assert r.json() == {"error": "503 from Medium", "id": "keep"}
    assert int(r.headers["content-length"]) == len(r.content)
    assert client.get("/api/_test/text").text == "model: Fast\n"
    sse = client.get("/api/_test/sse").text
    assert '"429 from Medium"' in sse and "event: done" in sse and "gpt-x" not in sse
    problem = client.get("/api/_test/missing")
    assert problem.status_code == 502 and problem.json()["detail"] == "The model High reasoning did not answer."
