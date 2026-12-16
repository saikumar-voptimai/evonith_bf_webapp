"""What a FurnaceMind turn reads besides the replayed text (user decisions 16 Dec 2026): the ratings of the
conversation's answers with their notes, the tools that failed in the previous answer, and the recent tool errors with
the failures the agent caught, written once."""

from __future__ import annotations

from types import SimpleNamespace

import agents.furnace_tools as ft
from agents.furnacemind import graph
from services import furnacemind as fm
from tests import furnacemind_fakes as fakes
from tests.test_api_furnacemind import FOLLOW_UP, PLOT, api, ask, call, deps, plant, store  # noqa: F401


def message(seq: int, role: str, content: str = "", parts=None, meta=None):
    return SimpleNamespace(seq=seq, role=role, content=content, parts=parts or [], meta=meta or {})


def rating(seq: int, value: str, comment: str = ""):
    return SimpleNamespace(seq=seq, rating=value, comment=comment)


def test_the_next_turn_reads_the_feedback_on_the_conversations_answers(store, plant) -> None:  # noqa: F811
    llm = fakes.ScriptedLLM()
    with api(store, deps(llm, plant)) as client:
        conversation = call(client, "op", "POST", "/api/fm/conversations", json={}).json()
        ask(client, conversation["id"], PLOT)
        first_system = llm.calls[-1][0]["content"]
        assert "FEEDBACK IN THIS CONVERSATION" not in first_system
        url = f"/api/fm/conversations/{conversation['id']}/messages/2/feedback"
        call(client, "op", "PUT", url, json={"rating": "down", "comment": "I asked only shift B, not the whole day."})
        ask(client, conversation["id"], FOLLOW_UP)
        system = llm.calls[-1][0]["content"]
        assert (
            "FEEDBACK IN THIS CONVERSATION (from the person asking; take it into account in this answer)\n"
            f'- Your answer to "{PLOT}" was rated needs work: "I asked only shift B, not the whole day." '
            "Do not repeat this."
        ) in system


def test_the_feedback_block_keeps_the_newest_ratings_with_their_questions() -> None:
    messages = [message(1, "user", "Show HMT for shift B"), message(2, "assistant", "...")]
    messages += [message(3, "user", "x", meta={"display": "Shift Pulse · B"}), message(4, "assistant")]
    block = fm.feedback_block(messages, [rating(2, "down"), rating(4, "up", "Good table.")])
    assert block.splitlines()[1:] == [
        '- Your answer to "Show HMT for shift B" was rated needs work. Answer differently this time.',
        '- Your answer to "Shift Pulse · B" was rated useful: "Good table."',
    ]
    many = [rating(2 * i, "up") for i in range(1, 10)]
    assert len(fm.feedback_block([], many).splitlines()) == 1 + fm.FEEDBACK_IN_PROMPT
    assert fm.feedback_block(messages, []) == ""
    long = fm.feedback_block(messages, [rating(2, "down", "word " * 200)])
    assert len(long.splitlines()[1]) < fm.FEEDBACK_NOTE_CHARS + 120


def test_the_next_turn_reads_the_tools_that_failed_in_the_previous_answer() -> None:
    failed = {"type": "tool_result", "name": "fetch_online_data", "ok": False, "content": "Tool failed: TimeoutError"}
    caught = {"type": "tool_result", "name": "fetch_ml_data", "ok": True, "content": "fetch_ml_data Error: no rows"}
    fine = {"type": "tool_result", "name": "execute_python_plot", "ok": True, "content": "Figure stored. Error bars."}
    earlier = message(2, "assistant", parts=[failed])
    previous = message(4, "assistant", parts=[{"type": "tool_call", "name": "x"}, failed, caught, fine])
    block = fm.failed_tools_block([message(1, "user"), earlier, message(3, "user"), previous, message(5, "user")])
    assert block.splitlines() == [
        "TOOLS THAT FAILED IN YOUR PREVIOUS ANSWER (do not call them the same way again; if the data cannot be "
        "fetched, say so)",
        "- fetch_online_data: Tool failed: TimeoutError",
        "- fetch_ml_data: fetch_ml_data Error: no rows",
    ]
    assert fm.failed_tools_block([message(1, "user"), message(2, "assistant", parts=[fine])]) == ""
    assert fm.failed_tools_block([message(1, "user")]) == ""


def test_a_failure_the_agent_catches_is_logged_once_and_a_tool_not_offered_is_not(tmp_path, monkeypatch) -> None:
    path = tmp_path / "tool_errors.md"
    monkeypatch.setattr(ft, "_TOOL_ERRORS_PATH", path)
    graph._log_tool_error("fetch_online_data", {"lookback": "8h"}, TimeoutError("InfluxDB did not answer in 30 s"))
    graph._log_tool_error("fetch_online_data", {"lookback": "8h"}, TimeoutError("InfluxDB did not answer in 30 s"))
    graph._log_tool_error("get_twin_snapshot", {}, PermissionError("not available in this turn"))
    text = path.read_text(encoding="utf-8")
    assert text.count("**Tool:** fetch_online_data") == 1 and "TimeoutError: InfluxDB did not answer" in text
    assert "get_twin_snapshot" not in text
    graph._log_tool_error("fetch_online_data", {"lookback": "1d"}, TimeoutError("InfluxDB did not answer in 30 s"))
    assert path.read_text(encoding="utf-8").count("**Tool:** fetch_online_data") == 2  # other parameters
