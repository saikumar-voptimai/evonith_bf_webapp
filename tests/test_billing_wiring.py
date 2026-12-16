"""Credits on the Svelte app's AI work (user decisions 16 Dec 2026), on a PostgreSQL ledger migrated with
``alembic -n billing upgrade head`` and the scripted model (each call 1,000 tokens in, 100 out: 0.04 credit at Medium):

* a question is one operation (``chat:<conversation>:<turn>``) whose credits stand under the answer, with a search;
* the credits routes: the summary, the month, the operations (a user sees their own; an administrator everyone's), an
  operation call by call (another user's question is not found), the month's total (administrators only);
* at 0 credits a question is refused with 402 before anything is stored, and answered again once credits are added;
* a scheduled job's run is one operation grouped by the job, its turns its steps, with each step's credits; when the
  credits are used up a run on request fails and a scheduled slot is skipped, with the message;
* a shift report's narrative and an optimiser commentary are charged, and made without the model at 0 credits.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from alembic import command

from agents.llm import meter
from data.billing.repository import BillingStore
from data.twin.repositories import Actor
from services import billing, optimiser_commentary, reports
from services import fm_tasks as svc
from services import furnacemind as fm
from tests import furnacemind_fakes as fakes
from tests.pg_server import fresh_database, needs_postgres, postgres_server
from tests.test_api_furnacemind import PLOT, api, call, deps, sqlite_store
from tests.test_billing import alembic_config
from tests.test_services_fm_tasks import FAST, SUP, ist, library_skill

pytestmark = needs_postgres

ADM = Actor("adm", "admin")
SOP = "What does the SOP say about tuyere leaks?"
USAGE = {"prompt_tokens": 1000, "completion_tokens": 100}
#: One call at Medium: 1.0 x 0.025 + 0.1 x 0.15.
CALL = 0.04


class MeteredLLM(fakes.ScriptedLLM):
    """The scripted model, counted as ``OpenRouterClient`` counts a completed call."""

    def _count(self) -> None:
        meter.record_llm(level="Medium", model=self.model, usage=USAGE)

    def chat_completions(self, **kwargs: Any) -> Any:
        out = super().chat_completions(**kwargs)
        self._count()
        return out

    def chat_completions_stream(self, **kwargs: Any) -> Any:
        out = super().chat_completions_stream(**kwargs)
        self._count()
        return out

    def generate(self, system_prompt: str, user_prompt: str, stop: Any = None) -> str:
        self._count()
        return "**Furnace today** - steady; the narrative of the shift."


@pytest.fixture(scope="module")
def pg_server():
    with postgres_server() as url:
        yield url


@pytest.fixture
def ledger(pg_server, monkeypatch):
    """The credits on (enforce) with a fresh ledger: the sink the API's start installs reads the same store."""
    with fresh_database(pg_server) as url:
        command.upgrade(alembic_config(url), "head")
        store = BillingStore.from_url(url)
        monkeypatch.setenv(billing.MODE_ENV, "enforce")
        billing.use(store)
        try:
            yield store
        finally:
            billing.reset()
            store.dispose()


@pytest.fixture()
def twin(tmp_path):
    store = sqlite_store(tmp_path / "twin.db")
    yield store
    store.dispose()


@pytest.fixture()
def plant(monkeypatch, tmp_path):
    import agents.furnace_tools as ft

    fakes.install_plant_data(monkeypatch, tmp_path)
    return ft.get_openai_tool_schemas()


def used_up() -> None:
    """This month's total set to what has been used."""
    billing.set_month_credits(ADM, billing.summary().used, "test: used up")


# ------------------------------------------------------------------------------------------------------- questions


def test_a_question_is_charged_under_its_answer_and_shown_on_the_credits_routes(ledger, twin, plant) -> None:
    with api(twin, deps(MeteredLLM(), plant)) as client:
        assert billing.sink() is not None  # installed at the API's start
        conversation = call(client, "op", "POST", "/api/fm/conversations", json={}).json()
        events = fm.parse_events(
            call(
                client, "op", "POST", f"/api/fm/conversations/{conversation['id']}/messages", json={"content": PLOT}
            ).text
        )
        answer = events[-1]["message"]
        assert answer["credits"] == pytest.approx(3 * CALL)  # two tool rounds and the answer
        key = answer["billing_key"]
        assert key.startswith(f"chat:{conversation['id']}:") and answer["meta"]["billing_key"] == key
        sop = fm.parse_events(
            call(
                client, "op", "POST", f"/api/fm/conversations/{conversation['id']}/messages", json={"content": SOP}
            ).text
        )[-1]["message"]
        assert sop["credits"] == pytest.approx(2 * CALL + 0.10)  # a document search costs 0.10
        stored = call(client, "op", "GET", f"/api/fm/conversations/{conversation['id']}").json()["messages"]
        assert [m["credits"] for m in stored if m["role"] == "assistant"] == [answer["credits"], sop["credits"]]

        head = call(client, "op", "GET", "/api/credits/summary").json()
        assert head["configured"] and head["mode"] == "enforce" and head["account"] == "plant"
        assert (head["total"], head["used"], head["status"]) == (10_000, 0.30, "ok")

        mine = call(client, "op", "GET", "/api/credits/operations").json()["operations"]
        assert [(o["feature"], o["calls"], o["searches"], o["credits"]) for o in mine] == [
            ("chat.question", 2, 1, 0.18),
            ("chat.question", 3, 0, 0.12),
        ]
        assert mine[1]["title"] == PLOT and mine[1]["href"] == f"/furnacemind?c={conversation['id']}"
        assert mine[1]["who"] == "op" and mine[1]["level"] == "Medium"
        assert call(client, "sup", "GET", "/api/credits/operations").json()["operations"] == []
        assert len(call(client, "adm", "GET", "/api/credits/operations").json()["operations"]) == 2

        detail = call(client, "op", "GET", f"/api/credits/operations/{key}").json()
        assert [(i["kind"], i["input_tokens"], i["credits"]) for i in detail["items"]] == [
            ("AI model call", 1000, CALL)
        ] * 3
        assert call(client, "sup", "GET", f"/api/credits/operations/{key}").status_code == 404
        assert call(client, "adm", "GET", f"/api/credits/operations/{key}").status_code == 200
        searched = call(client, "op", "GET", f"/api/credits/operations/{sop['billing_key']}").json()["items"]
        assert [i["kind"] for i in searched] == ["AI model call", "Document search", "AI model call"]

        month = call(client, "op", "GET", "/api/credits").json()
        assert month["by_person"] is None and [f["feature"] for f in month["by_feature"]] == ["chat.question"]
        assert [r["label"] for r in month["rates"]["levels"]] == ["Fast", "Medium", "High reasoning"]
        assert call(client, "adm", "GET", "/api/credits").json()["by_person"] == [
            {"person": "op", "times": 2, "credits": 0.30}
        ]
        body = str(month) + str(detail)
        assert "fake/scripted" not in body and "model" not in detail


def test_at_zero_credits_a_question_is_refused_before_anything_is_stored(ledger, twin, plant) -> None:
    with api(twin, deps(MeteredLLM(), plant)) as client:
        conversation = call(client, "op", "POST", "/api/fm/conversations", json={}).json()
        url = f"/api/fm/conversations/{conversation['id']}/messages"
        call(client, "op", "POST", url, json={"content": PLOT})
        assert call(client, "op", "PUT", "/api/credits/budget", json={"total": 1}).status_code == 403
        set_to = call(client, "adm", "PUT", "/api/credits/budget", json={"total": 0.12, "note": "test"})
        assert set_to.status_code == 200 and set_to.json()["status"] == "used_up"

        refused = call(client, "op", "POST", url, json={"content": PLOT})
        assert refused.status_code == 402 and refused.headers["content-type"] == "application/problem+json"
        assert refused.json()["title"] == "Credits used up" and refused.json()["detail"] == meter.USED_UP_MESSAGE
        assert call(client, "op", "GET", f"/api/fm/conversations/{conversation['id']}").json()["message_count"] == 2
        assert call(client, "op", "GET", "/api/credits").json()["by_feature"][0]["refused"] == 1

        call(client, "adm", "PUT", "/api/credits/budget", json={"total": 10_000, "note": "test: restored"})
        assert call(client, "op", "POST", url, json={"content": PLOT}).status_code == 200
        entries = call(client, "adm", "GET", "/api/credits").json()["entries"]
        assert [(e["kind"], e["credits"]) for e in entries] == [
            ("grant", 10_000),
            ("adjust", -9999.88),
            ("adjust", 9999.88),
        ]


# ------------------------------------------------------------------------------------------------------------ jobs


@pytest.fixture()
def agent(monkeypatch, tmp_path):
    import agents.furnace_tools as ft

    fakes.install_plant_data(monkeypatch, tmp_path)
    fm.use(deps(MeteredLLM(), ft.get_openai_tool_schemas()))
    yield
    fm.use(None)


def test_a_jobs_run_is_one_operation_with_its_steps_and_their_credits(ledger, twin, agent) -> None:
    library_skill(twin, "fuel_plot", PLOT, name="Fuel plot")
    library_skill(twin, "unstable_shifts", "Which earlier shifts were unstable?", tools=["search_shift_history"])
    task = svc.save_task(
        twin,
        SUP,
        svc.TaskSave(
            name="Morning brief",
            skills=[{"slug": "fuel_plot"}, {"slug": "unstable_shifts"}],
            instruction="Write the morning brief from the notes.",
            tools=["fetch_ml_data", "execute_python_plot", "search_shift_history"],
        ),
    )
    run = svc.request_run(twin, task.id, "sup")
    view = svc.execute_run(twin, run.id, settings=FAST, sleep=lambda s: None)
    assert view.status == "complete", view.error
    assert [s.credits for s in view.steps] == pytest.approx([3 * CALL, 2 * CALL + 0.10, CALL])
    assert view.credits == pytest.approx(sum(s.credits for s in view.steps))
    assert view.billing_key == f"fmrun:{run.id}"

    ops = billing.operations(actor_id=None).operations
    assert [(o.key, o.feature, o.credits) for o in ops] == [(view.billing_key, "job.run", pytest.approx(view.credits))]
    detail = billing.operation_detail(view.billing_key)
    assert detail.title == "Job: Morning brief" and detail.who == "sup" and detail.searches == 1
    assert [(s.step, s.credits) for s in detail.steps] == [
        ("Step 1 of 2: Fuel plot", pytest.approx(3 * CALL)),
        ("Step 2 of 2: Unstable Shifts", pytest.approx(2 * CALL + 0.10)),
        ("Composing the answer", pytest.approx(CALL)),
    ]
    assert svc.get_task(twin, task.id).credits_month == pytest.approx(view.credits)
    answers = [m for m in fm.load_conversation(twin, view.conversation_id).messages if m.role == "assistant"]
    assert [m.credits for m in answers] == [s.credits for s in view.steps]
    assert {m.billing_key for m in answers} == {view.billing_key}


def test_with_the_credits_used_up_a_run_fails_and_a_scheduled_slot_is_skipped(ledger, twin, agent) -> None:
    on_request = svc.save_task(twin, SUP, svc.TaskSave(name="Fuel plot", instruction=PLOT))
    scheduled = svc.save_task(
        twin, SUP, svc.TaskSave(name="Hourly", instruction=PLOT, schedule=svc.TaskSchedule(times=["09:00"])),
        now=ist(2026, 12, 11, 8, 0),
    )  # fmt: skip
    first = svc.execute_run(twin, svc.request_run(twin, on_request.id, "sup").id, settings=FAST, sleep=lambda s: None)
    assert first.credits == pytest.approx(3 * CALL)
    used_up()

    failed = svc.execute_run(twin, svc.request_run(twin, on_request.id, "sup").id, settings=FAST)
    assert (failed.status, failed.error, failed.conversation_id) == ("failed", meter.USED_UP_MESSAGE, None)
    (queued,) = svc.dispatch(twin, now=ist(2026, 12, 11, 9, 1))
    assert queued.task_id == uuid_of(scheduled.id)
    skipped = svc.execute_run(twin, queued.id, settings=FAST)
    assert skipped.status == "skipped"
    assert skipped.error == f"Not run at 11 Dec 09:00 IST: {meter.USED_UP_MESSAGE}"
    refused = billing.credits_view(admin=True).by_feature
    assert [(f.feature, f.times, f.refused) for f in refused] == [("job.run", 1, 2)]


def uuid_of(text: str) -> Any:
    import uuid

    return uuid.UUID(text)


# ------------------------------------------------------------------------------------- report narrative, commentary


def test_a_report_narrative_is_charged_and_left_out_at_zero_credits(ledger, monkeypatch) -> None:
    from reports.furnace_report import service as report_service
    from tests.test_services_reports import SHIFT, FakeFetcher

    monkeypatch.setattr(report_service, "ShiftFetcher", FakeFetcher)
    FakeFetcher.fail = False
    report = reports.generate(SHIFT, client_factory=MeteredLLM, billing_key="report:job-1", requested_by="scheduler")
    assert report.narrative.status == "ok" and report.narrative.credits == pytest.approx(CALL)
    assert billing.credits_for(["report:job-1"]) == {"report:job-1": pytest.approx(CALL)}
    detail = billing.operation_detail("report:job-1")
    assert detail.feature == "report.narrative" and detail.href == "/reports?date=2026-10-26&shift=B"
    assert reports.job_result(report, None)["narrative_credits"] == pytest.approx(CALL)

    used_up()
    without = reports.generate(SHIFT, client_factory=MeteredLLM, billing_key="report:job-2")
    assert (without.narrative.status, without.narrative.error) == ("skipped", meter.USED_UP_MESSAGE)
    assert without.narrative.text is None and without.data is not None
    assert reports.report_status(without.narrative.status) == "no_narrative"


def test_an_optimiser_commentary_is_charged_and_refused_at_zero_credits(ledger, monkeypatch) -> None:
    context = SimpleNamespace(is_usable=True, text="the run", missing=[])
    monkeypatch.setattr(optimiser_commentary, "run_context", lambda *a, **k: context)
    run = {"id": "run-1", "status": "ok", "inputs": {}, "result": {}}
    values = optimiser_commentary.generate(
        run, client_factory=MeteredLLM, billing_key="commentary:job-1", requested_by="sup", now=datetime.now(UTC)
    )
    assert values["status"] == "ok" and values["body"].startswith("**Furnace today**")
    assert billing.credits_for(["commentary:job-1"]) == {"commentary:job-1": pytest.approx(CALL)}
    shown = optimiser_commentary.view(
        {**values, "id": "c-1", "job_id": "job-1"}, billing.credits_for(["commentary:job-1"])
    )
    assert shown["credits"] == pytest.approx(CALL)

    used_up()
    refused = optimiser_commentary.generate(run, client_factory=MeteredLLM, billing_key="commentary:job-2")
    assert (refused["status"], refused["error"], refused["tries"]) == ("failed", meter.USED_UP_MESSAGE, 0)
