"""Demo mode (demo branch, 16 Nov 2026): the name rules of ``config/demo.yml``, the redaction of every kind of twin-api
response, the version route's labels and what FurnaceMind's model reads."""

from __future__ import annotations

import json

import pytest
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.testclient import TestClient

from utils import demo

SENSITIVE = (
    "evonith",
    "wardha",
    "lloyds",
    "nmdc",
    "geomin",
    "gomti",
    "donimalai",
    "jayaswal",
    "titani",
    "acore",
    "bacheli",
    "kirandul",
    "bf-02",
    "sp-02",
)


@pytest.fixture()
def demo_on(monkeypatch):
    monkeypatch.setenv("BF_DEMO", "1")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("BF-02, Evonith Steel", "BF-1, Demo Steel"),
        ("Evonith Steel Limited, Wardha", "Demo Steel, the plant site"),
        ("LLOYDS CLO", "SOURCE B CLO"),
        ("Lloyds pellet", "Source B pellet"),
        ("NMDC DONIMALAI", "SOURCE C"),
        ("Donimalai oversize return", "Source C oversize return"),
        ("SINTER (SP-02)", "SINTER (SP-1)"),
        ("ACORE IND.PVT LTD", "SOURCE H"),
        ("Geomin CLO 14.1 %", "Source A CLO 14.1 %"),
        ("from slide 46 of the client deck BF02_FORGE_TRACE_STRATA, 27 Oct 2026", "from slide 46 of the demo deck"),
        ("bucket bf2_evonith_raw", "bucket plant_data"),
        ("coke rate 302.2 kg/tHM", "coke rate 302.2 kg/tHM"),
        ("disk E:\\Work\\EvonithSteel\\webapp 16 %", "disk the app disk 16 %"),
        ("disk /home/bfapp/evonith_webapp 16 %", "disk the app disk 16 %"),
        ("EvonithSteel", "DemoSteel"),
    ],
)
def test_rules(text, expected):
    assert demo.redact_text(text) == expected


def test_ids_stay_for_the_app_and_change_for_the_model():
    text = "ore ids lloyds_clo, nmdc_rom, geomin_clo; coke_rate stays"
    assert demo.redact_text(text) == text  # the SPA sends these ids back on a save
    model = demo.redact_for_model(text)
    assert "source_b_clo" in model and "source_i_rom" in model and "source_a_clo" in model
    assert "coke_rate stays" in model
    assert not any(word in model.lower() for word in SENSITIVE)


def test_redact_walks_keys_values_and_lists():
    value = {"Lloyds CLO": [{"name": "Gomti CLO", "pct": 4.2}], "count": 3, "ok": True, "none": None}
    assert demo.redact(value) == {
        "Source B CLO": [{"name": "Source D CLO", "pct": 4.2}],
        "count": 3,
        "ok": True,
        "none": None,
    }


def test_people_and_labels(demo_on):
    assert demo.person("sai.kumar") == "engineer"
    assert demo.person("scheduler") == "scheduler"
    assert demo.person(None) is None
    assert demo.labels() == {"product": "CoOperate", "furnace": "BF-1", "site": "Demo Steel"}


def test_labels_outside_demo(monkeypatch):
    monkeypatch.delenv("BF_DEMO", raising=False)
    assert not demo.enabled()
    assert demo.labels() == demo.PLANT


def test_json_bytes_keep_unicode_and_newlines():
    body = json.dumps({"note": "Lloyds CLO\nσ(coke) 2 kg/tHM", "n": 1.5}).encode()
    out = json.loads(demo.redact_json_bytes(body))
    assert out == {"note": "Source B CLO\nσ(coke) 2 kg/tHM", "n": 1.5}
    assert demo.redact_json_bytes(b"not json Lloyds") == b"not json Source B"


def test_sse_event():
    event = b'event: token\nid: 7\ndata: {"text": "Evonith BF-02"}'
    out = demo.redact_sse_event(event).split(b"\n")
    assert out[:2] == [b"event: token", b"id: 7"]
    assert json.loads(out[2][len(b"data: ") :]) == {"text": "Demo BF-1"}
    assert demo.redact_sse_event(b"data: plain Wardha") == b"data: plain the plant site"


@pytest.fixture()
def client():
    from api.main import create_app
    from api.settings import ApiSettings

    app = create_app(ApiSettings(static_dir=None))

    @app.get("/api/_test/json")
    def as_json() -> dict:
        return {"material": "LLOYDS CLO", "id": "lloyds_clo", "site": "Wardha"}

    @app.get("/api/strata/_test")
    def strata_view() -> dict:
        return {"blend": {"lloyds_clo": 12.5, "nmdc_rom": 2.0, "sinter": 61.6}}

    @app.get("/api/_test/csv")
    def as_csv() -> PlainTextResponse:
        return PlainTextResponse("material,pct\nGeomin CLO,14.1\n", media_type="text/csv")

    @app.get("/api/_test/sse")
    def as_sse() -> StreamingResponse:
        def events():
            yield b'event: token\ndata: {"text": "Lloyds"}\n\n'
            yield b'event: token\ndata: {"text": "Gom'  # an event split over two chunks
            yield b'ti CLO"}\n\nevent: done\ndata: {}\n\n'

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/api/_test/missing")
    def missing() -> dict:
        from api.errors import ApiError

        raise ApiError(404, "No run for Evonith BF-02.")

    return TestClient(app, raise_server_exceptions=False)


def test_responses_unchanged_outside_demo(client, monkeypatch):
    monkeypatch.delenv("BF_DEMO", raising=False)
    assert client.get("/api/_test/json").json()["material"] == "LLOYDS CLO"
    body = client.get("/api/version").json()
    assert body["demo"] is False and body["demo_notice"] is None
    assert (body["product"], body["furnace"], body["site"]) == (demo.PRODUCT, demo.PLANT["furnace"], demo.PLANT["site"])


def test_responses_redacted_in_demo(client, demo_on):
    r = client.get("/api/_test/json")
    assert r.json() == {"material": "SOURCE B CLO", "id": "lloyds_clo", "site": "the plant site"}
    assert int(r.headers["content-length"]) == len(r.content)

    csv = client.get("/api/_test/csv")
    assert csv.text == "material,pct\nSource A CLO,14.1\n"

    sse = client.get("/api/_test/sse").text
    assert '{"text":"Source B"}' in sse and '{"text":"Source D CLO"}' in sse and "event: done" in sse
    assert not any(word in sse.lower() for word in SENSITIVE)

    strata = client.get("/api/strata/_test").json()  # a view that shows ids as text: ids replaced too
    assert strata == {"blend": {"source_b_clo": 12.5, "source_i_rom": 2.0, "sinter": 61.6}}

    problem = client.get("/api/_test/missing")
    assert problem.status_code == 404
    assert problem.json()["detail"] == "No run for Demo BF-1."

    version = client.get("/api/version").json()
    assert version["demo"] is True and version["demo_notice"].startswith("Demo data.")
    assert (version["product"], version["furnace"], version["site"]) == ("CoOperate", "BF-1", "Demo Steel")


def test_furnacemind_tool_results_for_the_model(demo_on, monkeypatch):
    from agents import furnace_tools

    monkeypatch.setattr(
        furnace_tools, "_execute_tool", lambda **_: '{"blend": {"lloyds_clo": 13.4}, "note": "Lloyds CLO at Wardha"}'
    )
    out = furnace_tools.execute_openai_tool_call(name="anything", arguments={})
    assert not any(word in out.lower() for word in SENSITIVE)
    assert json.loads(out) == {"blend": {"source_b_clo": 13.4}, "note": "Source B CLO at the plant site"}


def _sqlite_store(tmp_path, name="twin.sqlite"):
    from data.twin.engine import build_engine, session_factory
    from data.twin.models import TwinBase
    from data.twin.repositories import TwinStore

    engine = build_engine(f"sqlite:///{(tmp_path / name).as_posix()}")
    TwinBase.metadata.create_all(engine)
    return TwinStore(session_factory(engine), engine)


def test_skill_conversation_titled_by_its_label(tmp_path):
    """The demo store is SQLite; a conversation a quick skill starts takes the skill's label as its title, not the
    instructions of its prompt."""
    store = _sqlite_store(tmp_path)
    skill = store.fm.create(owner="op", reasoning_level="Medium")
    store.fm.append(
        skill.id,
        role="user",
        content="SKILL: Slag & Burden Check. The numbers below are computed ... do not recompute them",
        meta={"skill": "slag_burden_check", "display": "Slag & Burden Check: the last 24 h against the week before"},
    )
    assert store.fm.get(skill.id).title == "Slag & Burden Check: the last 24 h against the week before"
    asked = store.fm.create(owner="op", reasoning_level="Medium")
    store.fm.append(asked.id, role="user", content="  Why did the\tfuel rate rise? ", meta={"display": " "})
    assert store.fm.get(asked.id).title == "Why did the fuel rate rise?"
    store.dispose()


def _demo_seed():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "demo_seed.py"
    spec = importlib.util.spec_from_file_location("demo_seed_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def test_seed_head_revision_is_the_last_migration():
    module, path = _demo_seed()
    newest = max((path.parents[1] / "alembic" / "twin" / "versions").glob("*.py")).stem  # 20261211_twin_0010_...
    assert module.head_revision() == "_".join(newest.split("_")[1:3])


def test_seed_upgrade_adds_the_missing_tables_and_keeps_the_records(tmp_path):
    """A demo store seeded before a release that added tables gets them, empty, and the head stamp; its rows stay."""
    from sqlalchemy import inspect, text

    from data.twin.models import FmTask, FmTaskRun, TwinBase

    module, _ = _demo_seed()
    url = f"sqlite:///{(tmp_path / 'demo.sqlite').as_posix()}"
    store = _sqlite_store(tmp_path, "demo.sqlite")
    store.fm.create(owner="op", reasoning_level="Medium")
    with store.engine.begin() as con:  # as seeded before twin_0010
        TwinBase.metadata.drop_all(con, tables=[FmTaskRun.__table__, FmTask.__table__])
        con.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL PRIMARY KEY)"))
        con.execute(text("INSERT INTO alembic_version VALUES ('twin_0009')"))
    store.dispose()

    assert module.upgrade(url) == ["fm_task", "fm_task_run"]
    assert module.upgrade(url) == []  # current: nothing to do
    store = _sqlite_store(tmp_path, "demo.sqlite")
    assert {"fm_task", "fm_task_run"} <= set(inspect(store.engine).get_table_names())
    with store.engine.connect() as con:
        assert con.execute(text("SELECT version_num FROM alembic_version")).scalar() == module.head_revision()
    assert len(store.fm.recent("op")) == 1 and store.fm_tasks.list() == []
    store.dispose()


def test_seed_upgrade_rebuilds_a_changed_table_with_its_rows(tmp_path):
    """twin_0011 on a demo store: a task's one skill becomes its skill list, a run may be partial; rows stay."""
    import json

    from sqlalchemy import text

    module, _ = _demo_seed()
    url = f"sqlite:///{(tmp_path / 'demo.sqlite').as_posix()}"
    store = _sqlite_store(tmp_path, "demo.sqlite")
    conversation = store.fm.create(owner="op", reasoning_level="Medium")
    old_task = (
        "CREATE TABLE fm_task (id CHAR(32) NOT NULL, owner VARCHAR(128) NOT NULL, owner_id VARCHAR(64), "
        "name VARCHAR(80) NOT NULL, instruction TEXT DEFAULT '' NOT NULL, skill VARCHAR(64), "
        "tools JSON DEFAULT '[]' NOT NULL, schedule JSON DEFAULT '{}' NOT NULL, reasoning_level VARCHAR(16) NOT NULL, "
        "enabled BOOLEAN DEFAULT (1) NOT NULL, created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL, "
        "next_run_at DATETIME, last_run_at DATETIME, CONSTRAINT pk_fm_task PRIMARY KEY (id))"
    )
    old_run = (
        "CREATE TABLE fm_task_run (id INTEGER NOT NULL, task_id CHAR(32) NOT NULL, \"trigger\" VARCHAR(16) NOT NULL, "
        "requested_by VARCHAR(128) NOT NULL, scheduled_for DATETIME, created_at DATETIME NOT NULL, "
        "started_at DATETIME, finished_at DATETIME, status VARCHAR(16) NOT NULL, conversation_id CHAR(32), "
        "job_id VARCHAR(64), summary TEXT DEFAULT '' NOT NULL, error TEXT, meta JSON DEFAULT '{}' NOT NULL, "
        "CONSTRAINT pk_fm_task_run PRIMARY KEY (id), "
        "CONSTRAINT ck_fm_task_run_status CHECK (status IN ('queued', 'running', 'complete', 'failed', 'skipped')), "
        "CONSTRAINT fk_fm_task_run_task_id_fm_task FOREIGN KEY(task_id) REFERENCES fm_task (id) ON DELETE CASCADE)"
    )
    with store.engine.begin() as con:  # as twin_0010 left them, with a task of one skill and its run
        con.execute(text("DROP TABLE fm_task_run"))
        con.execute(text("DROP TABLE fm_task"))
        con.execute(text(old_task))
        con.execute(text(old_run))
        task = "INSERT INTO fm_task (id, owner, name, skill, reasoning_level, created_at, updated_at) VALUES "
        con.execute(text(task + "('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'sup', 'Pulse', 'shift_pulse', 'Medium', '2026-12-11', '2026-12-11')"))
        con.execute(text(task + "('bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb', 'sup', 'Ask', NULL, 'Medium', '2026-12-11', '2026-12-11')"))
        con.execute(
            text(
                "INSERT INTO fm_task_run (id, task_id, \"trigger\", requested_by, created_at, status, conversation_id) "
                "VALUES (1, 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'user', 'sup', '2026-12-11', 'complete', :c)"
            ),
            {"c": conversation.id.hex},
        )
    store.dispose()

    assert module.upgrade(url) == ["fm_task", "fm_task_run"]
    assert module.upgrade(url) == []
    store = _sqlite_store(tmp_path, "demo.sqlite")
    with store.engine.connect() as con:
        rows = con.execute(text("SELECT name, skills, revision FROM fm_task ORDER BY name")).all()
        assert [(n, json.loads(s), r) for n, s, r in rows] == [
            ("Ask", [], 1),
            ("Pulse", [{"slug": "shift_pulse", "version": None}], 1),
        ]
        run = con.execute(text("SELECT status, task_id FROM fm_task_run")).one()
        sql = con.execute(text("SELECT sql FROM sqlite_master WHERE name = 'fm_task_run'")).scalar()
    assert tuple(run) == ("complete", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa") and "'partial'" in sql and "REFERENCES fm_task (id)" in sql
    assert [t.name for t in store.fm_tasks.list()] == ["Ask", "Pulse"]
    assert len(store.fm.recent("op")) == 1
    store.dispose()


def test_sqlite_store_gives_aware_times(tmp_path):
    """Times read from a SQLite twin store carry UTC, as from PostgreSQL (the SPA would read naive ones as local)."""
    from datetime import UTC, datetime

    store = _sqlite_store(tmp_path)
    at = datetime(2026, 11, 16, 8, 45, tzinfo=UTC)
    created = store.fm.create(owner="op", reasoning_level="Medium", at=at)
    row = store.fm.get(created.id)
    assert row.created_at == at and row.created_at.tzinfo is not None
    store.dispose()


def test_llm_messages_for_the_model(demo_on):
    from agents.llm.llm_client import messages_for_model

    messages = [
        {"role": "system", "content": "Advisor for Evonith BF-02."},
        {"role": "user", "content": [{"type": "text", "text": "blend lloyds_clo 13.4 %, Geomin CLO 14.1 %"}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
    ]
    out = messages_for_model(messages)
    assert out[0]["content"] == "Advisor for Demo BF-1."
    assert out[1]["content"][0]["text"] == "blend source_b_clo 13.4 %, Source A CLO 14.1 %"
    assert out[2] == messages[2]
    assert messages[0]["content"] == "Advisor for Evonith BF-02."  # the caller's list is not changed


def test_llm_messages_unchanged_outside_demo(monkeypatch):
    from agents.llm.llm_client import messages_for_model

    monkeypatch.delenv("BF_DEMO", raising=False)
    messages = [{"role": "user", "content": "lloyds_clo at Wardha"}]
    assert messages_for_model(messages) is messages


def test_llm_tool_descriptions_for_the_model(demo_on, monkeypatch):
    """The tool schemas the model reads name no plant in demo mode; names, parameters and enum values stay."""
    from agents.furnace_tools import get_openai_tool_schemas
    from agents.llm.llm_client import tools_for_model

    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_plant_facts",
                "description": "The fact register of Evonith BF-02.",
                "parameters": {
                    "type": "object",
                    "properties": {"ore": {"type": "string", "enum": ["lloyds_clo"], "description": "Lloyds ore"}},
                },
            },
        }
    ]
    out = tools_for_model(tools)
    function = out[0]["function"]
    assert function["name"] == "lookup_plant_facts" and function["description"] == "The fact register of Demo BF-1."
    assert function["parameters"]["properties"]["ore"] == {
        "type": "string",
        "enum": ["lloyds_clo"],
        "description": "Source B ore",
    }
    assert tools[0]["function"]["description"] == "The fact register of Evonith BF-02."  # the caller's list stays
    text = json.dumps(tools_for_model(get_openai_tool_schemas())).lower()
    assert not [name for name in SENSITIVE if name in text]
    monkeypatch.delenv("BF_DEMO", raising=False)
    assert tools_for_model(tools) is tools
