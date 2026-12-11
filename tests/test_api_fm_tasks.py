"""Scheduled FurnaceMind job routes (``/api/fm/tasks``, 11-12 Dec 2026): every signed-in user reads, a supervisor
creates and runs, the owner or an administrator changes and deletes; the form's options carry the models and the
library; a run on request goes through the worker's handler (called in-process, fake job queue) and its steps and
answer are read back with the conversation. SQLite twin store."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from api.live import job_store
from services import furnacemind as fm
from services.events import MemoryEventBus
from services.jobs import CATALOG
from tests import furnacemind_fakes as fakes
from tests.test_api_auth import PASSWORDS, build
from tests.test_api_furnacemind import PLOT
from tests.test_api_live import session_cookie
from tests.test_api_optimiser import FakeJobs
from tests.test_api_optimiser import twin as twin  # noqa: F401 - the SQLite twin store fixture
from worker.kinds import fm_tasks as fm_task_kind
from worker.runtime import JobContext

URL = "/api/fm/tasks"
TASK = {
    "name": "Fuel plot",
    "instruction": PLOT,
    "tools": ["fetch_ml_data", "execute_python_plot"],
    "schedule": {"kind": "times", "times": ["06:15", "14:15", "22:15"]},
}


@pytest.fixture()
def api(twin, monkeypatch, tmp_path):  # noqa: F811
    import agents.furnace_tools as ft

    fakes.install_plant_data(monkeypatch, tmp_path)
    fm.use(
        fm.Dependencies(
            llm=lambda level: fakes.ScriptedLLM(),
            tools=ft.get_openai_tool_schemas,
            system_prompt=lambda **kw: "test prompt",
            resources=fakes.resources,
            history_window=lambda: 8,
        )
    )
    jobs = FakeJobs()
    app = build()
    app.dependency_overrides[job_store] = lambda: jobs
    with TestClient(app, base_url="https://testserver") as client:
        cookies = {u: session_cookie(app, u) for u in PASSWORDS}
        yield client, cookies, jobs
    fm.use(None)


def call(api, method: str, user: str | None, url: str, **kw: Any):
    client, cookies, _ = api
    return client.request(method, url, headers={"Cookie": cookies[user]} if user else {}, **kw)


def work(api, job_id: str) -> dict[str, Any]:
    """The queued job's worker function, in this process (as the worker runs it)."""
    _, _, jobs = api
    record = jobs.records[job_id]
    kind = CATALOG[record.kind]
    job = JobContext(job_id=job_id, kind=kind, attempt=1, store=jobs, bus=MemoryEventBus(), pool=None)
    return asyncio.run(fm_task_kind.run_task(job, kind.params.model_validate(record.params)))


def test_every_route_has_its_role() -> None:
    from api.auth import required_role_of

    routes = {
        (r.path, *sorted(r.methods)): {required_role_of(d.call) for d in r.dependant.dependencies} - {None}
        for r in build().routes
        if isinstance(r, APIRoute) and r.path.startswith(URL)
    }
    supervisor = {(URL, "POST"), (f"{URL}/{{task_id}}", "PUT"), (f"{URL}/{{task_id}}", "DELETE"),
                  (f"{URL}/{{task_id}}/runs", "POST")}  # fmt: skip
    assert set(routes) == supervisor | {
        (f"{URL}/options", "GET"),
        (URL, "GET"),
        (f"{URL}/runs/{{run_id}}", "GET"),
        (f"{URL}/{{task_id}}", "GET"),
        (f"{URL}/{{task_id}}/runs", "GET"),
    }
    for route, roles in routes.items():
        assert ("supervisor" in roles) == (route in supervisor), route


def test_users_read_supervisors_write_and_owners_change(api) -> None:
    assert call(api, "GET", None, URL).status_code == 401
    assert call(api, "POST", "op", URL, json=TASK).status_code == 403
    r = call(api, "POST", "sup", URL, json=TASK)
    assert r.status_code == 201, r.text
    task = r.json()
    assert task["owner"] == "sup" and task["schedule_text"] == "Every day at 06:15, 14:15 and 22:15 IST"
    assert task["next_run_at"] is not None and task["last_run"] is None
    assert [t["name"] for t in call(api, "GET", "op", URL).json()] == ["Fuel plot"]
    options = call(api, "GET", "op", f"{URL}/options").json()
    assert {t["name"] for t in options["tools"]} >= {"fetch_ml_data", "get_twin_snapshot"}
    assert [p["id"] for p in options["presets"]][0] == "shift_end" and options["templates"]
    assert [(m["key"], m["recommended"]) for m in options["models"]] == [
        ("Low", False),
        ("Medium", True),
        ("High", False),
    ]
    assert options["interval_minutes"][0] == 15 and options["max_skills"] == 5
    assert {"shift_pulse", "handover_note"} <= {s["slug"] for s in options["library"]}

    quarter = {**TASK, "name": "Quarter", "schedule": {"kind": "interval", "every_minutes": 15}, "enabled": False}
    r = call(api, "POST", "sup", URL, json={**quarter, "skills": [{"slug": "gas_flow_lens"}], "reasoning_level": "Low"})
    assert r.status_code == 201, r.text
    assert (r.json()["runs_per_day"], r.json()["skills"][0]["name"]) == (96.0, "Gas Flow Lens")
    too_often = {**quarter, "schedule": {"kind": "interval", "every_minutes": 10}}
    assert call(api, "POST", "sup", URL, json=too_often).status_code == 422
    assert call(api, "DELETE", "sup", f"{URL}/{r.json()['id']}").status_code == 204

    changed = {**TASK, "name": "Fuel plot, paused", "enabled": False}
    assert call(api, "PUT", "sup", f"{URL}/{task['id']}", json=changed).json()["next_run_at"] is None
    assert call(api, "PUT", "op", f"{URL}/{task['id']}", json=changed).status_code == 403
    r = call(api, "PUT", "adm", f"{URL}/{task['id']}", json={**changed, "name": "By the admin"})
    assert r.status_code == 200 and r.json()["owner"] == "sup"
    assert call(api, "POST", "sup", URL, json={"name": "Nothing to ask"}).status_code == 422
    bad_skill = {**TASK, "skill": "no_such_skill"}
    assert call(api, "POST", "sup", URL, json=bad_skill).status_code == 422
    assert call(api, "DELETE", "sup", f"{URL}/{task['id']}").status_code == 204
    assert call(api, "GET", "op", f"{URL}/{task['id']}").status_code == 404


def test_a_run_on_request_is_answered_by_the_worker_and_read_back(api) -> None:
    task = call(api, "POST", "sup", URL, json=TASK).json()
    r = call(api, "POST", "sup", f"{URL}/{task['id']}/runs")
    assert r.status_code == 202, r.text
    started = r.json()
    run_id, job_id = started["run"]["id"], started["job"]["id"]
    assert started["run"]["status"] == "queued" and started["job"]["kind"] == "fm.task"
    assert call(api, "POST", "sup", f"{URL}/{task['id']}/runs").status_code == 409  # still queued

    result = work(api, job_id)
    assert result["status"] == "complete" and result["figures"] == 1 and result["job_id"] == job_id

    runs = call(api, "GET", "op", f"{URL}/{task['id']}/runs").json()
    assert [(x["id"], x["status"], x["trigger"]) for x in runs] == [(run_id, "complete", "user")]
    detail = call(api, "GET", "op", f"{URL}/runs/{run_id}").json()
    assert detail["task_name"] == "Fuel plot" and detail["tools"] == TASK["tools"]
    assert [m["role"] for m in detail["conversation"]["messages"]] == ["user", "assistant"]
    assert detail["can_continue"] is False  # the conversation is the owner's
    assert call(api, "GET", "sup", f"{URL}/runs/{run_id}").json()["can_continue"] is True
    assert call(api, "GET", "sup", URL).json()[0]["last_run"]["id"] == run_id
    assert call(api, "GET", "op", f"{URL}/runs/999").status_code == 404


def test_a_run_of_library_skills_reports_its_steps(api, twin) -> None:  # noqa: F811
    from data.twin.repositories import Actor
    from services import fm_skills

    fm_skills.create_skill(
        twin,
        Actor("sup", "supervisor"),
        fm_skills.SkillCreate(
            collection="library",
            slug="fuel_plot",
            doc=fm_skills.SkillDoc(
                name="Fuel plot", description="", tools=["fetch_ml_data", "execute_python_plot"], body=PLOT
            ),
            publish=True,
        ),
    )
    body = {**TASK, "name": "Brief", "instruction": "Sum up.", "skills": [{"slug": "fuel_plot"}]}
    task = call(api, "POST", "sup", URL, json=body).json()
    started = call(api, "POST", "sup", f"{URL}/{task['id']}/runs").json()
    result = work(api, started["job"]["id"])
    assert result["status"] == "complete", result
    detail = call(api, "GET", "op", f"{URL}/runs/{started['run']['id']}").json()
    assert detail["skills"] == [{"slug": "fuel_plot", "version": 1, "name": "Fuel plot"}]
    assert (detail["revision"], detail["reasoning_level"]) == (1, "Medium")
    assert [(s["kind"], s["status"]) for s in detail["run"]["steps"]] == [
        ("skill", "complete"),
        ("compose", "complete"),
    ]
    assert [m["role"] for m in detail["conversation"]["messages"]] == ["user", "assistant", "user", "assistant"]
