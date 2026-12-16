"""FurnaceMind preferences and the AI check of a feedback note (``services.fm_preferences``, user decisions 16 Dec
2026), on a SQLite twin store and the scripted model:

* who writes which preference (personal: anyone, their own; plant-wide: supervisors and administrators, who also make
  a personal one plant-wide), the limits, the audit rows;
* the block sent to the model: the plant's first, the asker's own, only those in force, at most ``BLOCK_CHARS``;
* the check of a thumbs-down note: a general wish becomes a preference of its author, a note on that answer only does
  not, an unreadable answer is recorded as failed, a note saved again meanwhile is left to its own check, and at 0
  credits the check is skipped;
* through the API: a thumbs-down note queues ``fm.feedback_review`` (thumbs up does not), the worker's handler stores
  the decision, the preference is listed and reaches the next answer's system prompt; the routes' roles;
* every other AI output reads them: a scheduled job's turns (and the owner's rating of its previous run), an optimiser
  commentary, a shift report's narrative.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from agents.llm import meter
from api.routers.jobs import optional_job_store
from data.twin.repositories import Actor
from services import fm_preferences as prefs
from services import fm_tasks as tasks
from services import furnacemind as fm
from services import optimiser_commentary, reports
from services.events import MemoryEventBus
from services.jobs import CATALOG
from tests import furnacemind_fakes as fakes
from tests.test_api_auth import PASSWORDS, build
from tests.test_api_furnacemind import PLOT
from tests.test_api_live import session_cookie
from tests.test_api_optimiser import FakeJobs
from tests.test_api_optimiser import twin as twin  # noqa: F401 - the SQLite twin store fixture
from tests.test_services_fm_tasks import FAST, SUP
from worker.kinds import fm_feedback as review_kind
from worker.runtime import JobContext

OP = Actor("op", "user")
OP2 = Actor("op2", "user")
ADM = Actor("adm", "admin")
GENERAL = "Always give fuel and coke rates in kg/tHM, rounded to one decimal."
SPECIFIC = "I asked only shift B, not the whole day."
WISH = "Give fuel and coke rates in kg/tHM, rounded to one decimal."


class ReviewingLLM(fakes.ScriptedLLM):
    """The scripted model; ``generate`` (the feedback check) answers ``reply`` and records what it was given."""

    def __init__(self, reply: str = "") -> None:
        super().__init__()
        self.reply = reply
        self.generated: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str, stop: Any = None) -> str:
        self.generated.append((system_prompt, user_prompt))
        return self.reply


def verdict(general: bool, preference: str = "", reason: str = "") -> str:
    return (
        "<think>hm</think>```json\n"
        + json.dumps({"general": general, "preference": preference, "reason": reason})
        + "\n```"
    )


def conversation(store, owner: str = "op", question: str = PLOT, answer: str = "The fuel rate rose 6 kg/tHM.") -> str:
    row = fm.create_conversation(store, owner=owner, owner_id=f"id-{owner}")
    store.fm.append(row.id, role="user", content=question)
    store.fm.append(row.id, role="assistant", content=answer)
    return str(row.id)


def audit_actions(store) -> list[str]:
    """The preference rows of the audit log, oldest first (the log reads newest first)."""
    return [e.action for e in reversed(store.audit.query()) if e.action.startswith("fm.preference")]


# ----------------------------------------------------------------------------------------------------- the writes


def test_who_writes_which_preference_and_every_change_is_audited(twin) -> None:  # noqa: F811
    mine = prefs.create(twin, OP, prefs.PreferenceSave(text="  Keep answers   short. "))
    assert (mine.scope, mine.owner, mine.text, mine.source, mine.editable) == ("personal", "op", "Keep answers short.",
                                                                               "manual", True)  # fmt: skip
    with pytest.raises(prefs.NotAllowed):
        prefs.create(twin, OP, prefs.PreferenceSave(text="Times in IST.", scope="plant"))
    plant = prefs.create(twin, SUP, prefs.PreferenceSave(text="Times in IST.", scope="plant"))
    assert (plant.scope, plant.owner) == ("plant", None)
    with pytest.raises(prefs.NotAllowed):
        prefs.change(twin, OP, plant.id, prefs.PreferenceChange(text="x"))
    with pytest.raises(prefs.NotAllowed):
        prefs.change(twin, OP2, mine.id, prefs.PreferenceChange(active=False))
    with pytest.raises(prefs.PreferenceError):
        prefs.change(twin, OP, mine.id, prefs.PreferenceChange(text="   "))
    assert prefs.change(twin, SUP, plant.id, prefs.PreferenceChange(text="Times in IST, 24-hour clock.")).text == (
        "Times in IST, 24-hour clock."
    )

    listed = prefs.list_preferences(twin, OP)
    assert [p.text for p in listed.personal] == ["Keep answers short."] and not listed.can_edit_plant
    assert [(p.text, p.editable) for p in listed.plant] == [("Times in IST, 24-hour clock.", False)]
    assert prefs.list_preferences(twin, OP2).personal == []
    assert prefs.list_preferences(twin, SUP).plant[0].editable

    with pytest.raises(prefs.NotAllowed):
        prefs.make_plant(twin, OP, mine.id)
    widened = prefs.make_plant(twin, SUP, mine.id)
    assert (widened.scope, widened.owner) == ("plant", None) and prefs.list_preferences(twin, OP).personal == []
    with pytest.raises(prefs.PreferenceError, match="plant-wide already"):
        prefs.make_plant(twin, SUP, mine.id)
    prefs.delete(twin, ADM, plant.id)
    assert [p.text for p in prefs.list_preferences(twin, OP).plant] == ["Keep answers short."]
    assert audit_actions(twin) == ["fm.preference.create", "fm.preference.create", "fm.preference.update",
                                   "fm.preference.plant", "fm.preference.delete"]  # fmt: skip


def test_a_person_has_at_most_twenty_preferences_in_force(twin, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(prefs, "MAX_PERSONAL", 3)
    made = [prefs.create(twin, OP, prefs.PreferenceSave(text=f"Rule {i}.")) for i in range(3)]
    with pytest.raises(prefs.PreferenceError, match="3 preferences in force"):
        prefs.create(twin, OP, prefs.PreferenceSave(text="Rule 4."))
    prefs.change(twin, OP, made[0].id, prefs.PreferenceChange(active=False))
    prefs.create(twin, OP, prefs.PreferenceSave(text="Rule 4."))
    with pytest.raises(prefs.PreferenceError):
        prefs.change(twin, OP, made[0].id, prefs.PreferenceChange(active=True))
    assert prefs.create(twin, OP2, prefs.PreferenceSave(text="Rule 1.")).owner == "op2"  # each person their own


# ------------------------------------------------------------------------------------------------------ the block


def test_the_block_puts_the_plants_first_and_stays_within_its_size(twin) -> None:  # noqa: F811
    assert prefs.format_block([], []) == ""
    assert prefs.format_block(["Times in IST."], ["Keep answers short."]) == (
        "OPERATOR PREFERENCES (follow them unless the question asks otherwise)\n"
        "Plant-wide:\n- Times in IST.\nYours:\n- Keep answers short."
    )
    long = prefs.format_block([f"Plant rule {i} " + "x" * 280 for i in range(10)], ["Mine " + "y" * 280])
    assert len(long) <= prefs.BLOCK_CHARS and "Plant rule 0" in long and "Mine" not in long

    prefs.create(twin, SUP, prefs.PreferenceSave(text="Times in IST.", scope="plant"))
    off = prefs.create(twin, OP, prefs.PreferenceSave(text="Use tables."))
    prefs.change(twin, OP, off.id, prefs.PreferenceChange(active=False))
    prefs.create(twin, OP, prefs.PreferenceSave(text="Keep answers short."))
    prefs.create(twin, OP2, prefs.PreferenceSave(text="Not op's."))
    block = prefs.prompt_block(twin, person="op")
    assert block.endswith("Plant-wide:\n- Times in IST.\nYours:\n- Keep answers short.")
    assert prefs.prompt_block(twin, person=None) == (
        "OPERATOR PREFERENCES (follow them unless the question asks otherwise)\nPlant-wide:\n- Times in IST."
    )
    assert prefs.prompt_block(None, person="op") == ""
    broken = SimpleNamespace(sessions=lambda: (_ for _ in ()).throw(RuntimeError("no store")))
    assert prefs.in_force(broken, person="op") == ([], [])  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------------ the check


def test_a_general_note_becomes_a_preference_and_a_specific_one_does_not(twin) -> None:  # noqa: F811
    conv = conversation(twin)
    fm.save_feedback(twin, conv, 2, OP, rating="down", comment=GENERAL, author_id="id-op")
    llm = ReviewingLLM(verdict(True, WISH, "A wish about units for every answer."))
    review = prefs.review_feedback(twin, conv, 2, llm=llm)
    assert review is not None and (review.decision, review.preference_text) == ("preference", WISH)
    system, user = llm.generated[0]
    assert system == prefs.REVIEW_SYSTEM and PLOT in user and GENERAL in user and "6 kg/tHM" in user
    (saved,) = prefs.list_preferences(twin, OP).personal
    assert (saved.id, saved.text, saved.source) == (review.preference_id, WISH, "feedback")
    assert saved.source_note.startswith("From your feedback on ") and PLOT[:40] in saved.source_note
    shown = fm.load_conversation(twin, conv).messages[1].feedback
    assert shown is not None and shown.review is not None and shown.review.decision == "preference"
    assert not shown.review_pending

    other = conversation(twin)
    fm.save_feedback(twin, other, 2, OP, rating="down", comment=SPECIFIC)
    specific = prefs.review_feedback(twin, other, 2, llm=ReviewingLLM(verdict(False, "", "About that answer.")))
    assert specific is not None and specific.decision == "conversation" and specific.preference_id is None
    assert len(prefs.list_preferences(twin, OP).personal) == 1

    third = conversation(twin)
    fm.save_feedback(twin, third, 2, OP, rating="down", comment="Wrong.")
    assert prefs.review_feedback(twin, third, 2, llm=ReviewingLLM("I think it is general.")).decision == "failed"

    # A note saved again clears the check; a check asked for the earlier save leaves the new one to its own check.
    before = twin.fm.feedback_on(conv, 2).updated_at
    again = fm.save_feedback(twin, conv, 2, OP, rating="down", comment="Shorter, please.")
    assert again.review is None and again.review_pending
    # Not shown as being checked once the check had its time (worker down, a note saved before the check existed).
    row = twin.fm.feedback_on(conv, 2)
    late = again.updated_at + timedelta(seconds=prefs.REVIEW_WAIT_S + 1)
    assert not fm.feedback_view(row, now=late).review_pending
    assert prefs.review_feedback(twin, conv, 2, checked=before, llm=ReviewingLLM(verdict(True, "x"))) is None
    # Thumbs up has nothing to check.
    fm.save_feedback(twin, other, 2, OP, rating="up", comment="Good.")
    assert prefs.review_feedback(twin, other, 2, llm=ReviewingLLM(verdict(True, "x"))) is None


def test_with_the_credits_used_up_the_check_is_skipped(twin) -> None:  # noqa: F811
    class UsedUp:
        def allow(self, op: Any) -> None:
            raise meter.CreditsUsedUp()

        def settle(self, op: Any) -> None:
            return None

    conv = conversation(twin)
    fm.save_feedback(twin, conv, 2, OP, rating="down", comment=GENERAL)
    llm = ReviewingLLM(verdict(True, WISH))
    meter.set_sink(UsedUp())
    try:
        review = prefs.review_feedback(twin, conv, 2, llm=llm)
    finally:
        meter.set_sink(None)
    assert review is not None and review.decision == "skipped" and "credits are used up" in review.reason
    assert llm.generated == [] and prefs.list_preferences(twin, OP).personal == []


# -------------------------------------------------------------------------------------------------------- the API


@pytest.fixture()
def api(twin, monkeypatch, tmp_path):  # noqa: F811
    import agents.furnace_tools as ft

    fakes.install_plant_data(monkeypatch, tmp_path)
    llm = ReviewingLLM(verdict(True, WISH, "A wish about units."))
    fm.use(
        fm.Dependencies(
            llm=lambda level: llm,
            tools=ft.get_openai_tool_schemas,
            system_prompt=lambda **kw: "test prompt",
            resources=fakes.resources,
            history_window=lambda: 8,
        )
    )
    jobs = FakeJobs()
    app = build()
    app.dependency_overrides[optional_job_store] = lambda: jobs
    with TestClient(app, base_url="https://testserver") as client:
        client.cookies_by_user = {u: session_cookie(app, u) for u in PASSWORDS}  # type: ignore[attr-defined]
        yield client, jobs, llm
    fm.use(None)


def call(client: TestClient, user: str, method: str, url: str, **kw: Any):
    return client.request(method, url, headers={"Cookie": client.cookies_by_user[user]}, **kw)  # type: ignore[attr-defined]


def work(jobs: FakeJobs, job_id: str) -> dict[str, Any]:
    record = jobs.records[job_id]
    kind = CATALOG[record.kind]
    job = JobContext(job_id=job_id, kind=kind, attempt=1, store=jobs, bus=MemoryEventBus(), pool=None)
    return asyncio.run(review_kind.review_feedback(job, kind.params.model_validate(record.params)))


def test_a_thumbs_down_note_is_checked_and_its_preference_reaches_the_next_answer(api) -> None:
    client, jobs, llm = api
    conv = call(client, "op", "POST", "/api/fm/conversations", json={}).json()["id"]
    messages = f"/api/fm/conversations/{conv}/messages"
    assert call(client, "op", "POST", messages, json={"content": PLOT}).status_code == 200

    up = call(client, "op", "PUT", f"{messages}/2/feedback", json={"rating": "up", "comment": "Good chart."}).json()
    assert (up["review"], up["review_pending"], jobs.records) == (None, False, {})
    down = call(client, "op", "PUT", f"{messages}/2/feedback", json={"rating": "down", "comment": GENERAL})
    assert down.status_code == 200 and down.json()["review_pending"] is True
    (job_id,) = jobs.records
    record = jobs.records[job_id]
    assert record.kind == "fm.feedback_review" and record.submitted_by == "op"
    assert (record.params["conversation_id"], record.params["seq"]) == (conv, 2)

    result = work(jobs, job_id)
    assert result["decision"] == "preference" and result["preference_text"] == WISH
    feedback = call(client, "op", "GET", f"/api/fm/conversations/{conv}").json()["messages"][1]["feedback"]
    assert feedback["review"]["decision"] == "preference" and feedback["review_pending"] is False
    listed = call(client, "op", "GET", "/api/fm/preferences").json()
    assert [(p["text"], p["source"]) for p in listed["personal"]] == [(WISH, "feedback")]
    (item,) = call(client, "op", "GET", "/api/fm/feedback").json()
    assert (item["rating"], item["comment"], item["question"], item["href"]) == (
        "down", GENERAL, PLOT, f"/furnacemind?c={conv}"
    )  # fmt: skip
    assert item["review"]["decision"] == "preference"

    calls = len(llm.calls)
    assert call(client, "op", "POST", messages, json={"content": PLOT}).status_code == 200
    system = llm.calls[calls][0]["content"]
    assert system.startswith("test prompt\n\nOPERATOR PREFERENCES") and f"Yours:\n- {WISH}" in system
    assert "FEEDBACK IN THIS CONVERSATION" in system and GENERAL in system


def test_without_a_job_queue_the_note_is_saved_unchecked(api) -> None:
    client, _jobs, _llm = api
    client.app.dependency_overrides[optional_job_store] = lambda: None  # type: ignore[attr-defined]
    conv = call(client, "op", "POST", "/api/fm/conversations", json={}).json()["id"]
    call(client, "op", "POST", f"/api/fm/conversations/{conv}/messages", json={"content": PLOT})
    saved = call(client, "op", "PUT", f"/api/fm/conversations/{conv}/messages/2/feedback",
                 json={"rating": "down", "comment": SPECIFIC}).json()  # fmt: skip
    assert (saved["comment"], saved["review"], saved["review_pending"]) == (SPECIFIC, None, False)


def test_the_preference_routes_answer_by_role(api) -> None:
    client, _jobs, _llm = api
    url = "/api/fm/preferences"
    from api.auth import required_role_of

    roles = {
        (r.path, *sorted(r.methods)): {required_role_of(d.call) for d in r.dependant.dependencies} - {None}
        for r in client.app.routes  # type: ignore[attr-defined]
        if isinstance(r, APIRoute) and (r.path.startswith(url) or r.path == "/api/fm/feedback")
    }
    supervisor = {(f"{url}/{{pref_id}}/plant", "POST")}
    assert len(roles) == 6 and {r for r, held in roles.items() if "supervisor" in held} == supervisor
    mine = call(client, "op", "POST", url, json={"text": "Keep answers short."})
    assert mine.status_code == 201 and mine.json()["owner"] == "op"
    assert call(client, "op", "POST", url, json={"text": "Times in IST.", "scope": "plant"}).status_code == 403
    assert call(client, "op", "POST", url, json={"text": "   "}).status_code == 422
    assert call(client, "op", "POST", url, json={"text": "x" * 301}).status_code == 422
    plant = call(client, "sup", "POST", url, json={"text": "Times in IST.", "scope": "plant"})
    assert plant.status_code == 201, plant.text
    pid, mid = plant.json()["id"], mine.json()["id"]
    assert call(client, "op", "PATCH", f"{url}/{pid}", json={"active": False}).status_code == 403
    assert call(client, "sup", "PATCH", f"{url}/{pid}", json={"active": False}).json()["active"] is False
    assert call(client, "op", "PATCH", f"{url}/999", json={"active": False}).status_code == 404
    assert call(client, "op", "POST", f"{url}/{mid}/plant").status_code == 403
    assert call(client, "sup", "POST", f"{url}/{mid}/plant").json()["scope"] == "plant"
    assert call(client, "op", "DELETE", f"{url}/{mid}").status_code == 403
    assert call(client, "adm", "DELETE", f"{url}/{mid}").status_code == 204
    assert call(client, "op", "GET", "/api/fm/feedback?everyone=true").status_code == 403
    assert call(client, "sup", "GET", "/api/fm/feedback?everyone=true").json() == []


# ------------------------------------------------------------------------------------------- the other AI outputs


def test_a_jobs_turns_read_the_owners_preferences_and_the_rating_of_its_previous_run(twin, monkeypatch, tmp_path):  # noqa: F811
    import agents.furnace_tools as ft

    fakes.install_plant_data(monkeypatch, tmp_path)
    llm = fakes.ScriptedLLM()
    fm.use(fm.Dependencies(llm=lambda level: llm, tools=ft.get_openai_tool_schemas,
                           system_prompt=lambda **kw: "test prompt", resources=fakes.resources,
                           history_window=lambda: 8))  # fmt: skip
    try:
        prefs.create(twin, SUP, prefs.PreferenceSave(text="Times in IST.", scope="plant"))
        prefs.create(twin, SUP, prefs.PreferenceSave(text="Lead with the fuel rate."))
        prefs.create(twin, OP, prefs.PreferenceSave(text="Not the owner's."))
        task = tasks.save_task(twin, SUP, tasks.TaskSave(name="Fuel plot", instruction=PLOT,
                                                         tools=["fetch_ml_data", "execute_python_plot"]))  # fmt: skip
        first = tasks.execute_run(twin, tasks.request_run(twin, task.id, "sup").id, settings=FAST)
        assert first.status == "complete" and first.answer_seq == 2
        system = llm.calls[0][0]["content"]
        assert "Plant-wide:\n- Times in IST.\nYours:\n- Lead with the fuel rate." in system
        assert "Not the owner's" not in system and "PREVIOUS RUN" not in system

        fm.save_feedback(twin, first.conversation_id, first.answer_seq, SUP, rating="down", comment="Too long.")
        calls = len(llm.calls)
        second = tasks.execute_run(twin, tasks.request_run(twin, task.id, "sup").id, settings=FAST)
        assert second.status == "complete"
        system = llm.calls[calls][0]["content"]
        assert "FEEDBACK ON THIS JOB'S PREVIOUS RUN" in system
        assert 'was rated needs work: "Too long." Do not repeat this.' in system
    finally:
        fm.use(None)


def test_the_commentary_and_the_narrative_read_the_preferences(monkeypatch) -> None:
    from reports.furnace_report import service as report_service
    from tests.test_services_reports import SHIFT, FakeFetcher

    llm = ReviewingLLM("**Furnace today** - steady.")
    block = prefs.format_block(["Times in IST."], ["Keep it short."])
    context = SimpleNamespace(is_usable=True, text="the run", missing=[])
    monkeypatch.setattr(optimiser_commentary, "run_context", lambda *a, **k: context)
    run = {"id": "run-1", "status": "ok", "inputs": {}, "result": {}}
    values = optimiser_commentary.generate(run, client_factory=lambda: llm, preferences=block, now=datetime.now(UTC))
    assert values["status"] == "ok" and llm.generated[-1][0] == f"{optimiser_commentary.SYSTEM_PROMPT}\n\n{block}"
    optimiser_commentary.generate(run, client_factory=lambda: llm, now=datetime.now(UTC))
    assert llm.generated[-1][0] == optimiser_commentary.SYSTEM_PROMPT

    monkeypatch.setattr(report_service, "ShiftFetcher", FakeFetcher)
    FakeFetcher.fail = False
    plant = prefs.format_block(["Times in IST."], [])
    report = reports.generate(SHIFT, client_factory=lambda: llm, preferences=plant)
    assert report.narrative.status == "ok" and llm.generated[-1][0].endswith(f"\n\n{plant}")
