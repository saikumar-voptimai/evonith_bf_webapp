"""FurnaceMind skill routes (``/api/fm/skill-files``, 12 Dec 2026): every signed-in user reads the skills, their
history and their files, a supervisor writes them; a change from an old revision answers 409, refused content 422;
files download as Markdown (one, the template, a folder as zip) and upload as text. SQLite twin store."""

from __future__ import annotations

import io
import zipfile
from typing import Any

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from agents.furnacemind import skill_forms
from services import fm_skills as svc
from tests.test_api_auth import PASSWORDS, build
from tests.test_api_live import session_cookie
from tests.test_api_optimiser import twin as twin  # noqa: F401 - the SQLite twin store fixture

URL = "/api/fm/skill-files"


@pytest.fixture()
def api(twin):  # noqa: F811
    app = build()
    with TestClient(app, base_url="https://testserver") as client:
        yield client, {u: session_cookie(app, u) for u in PASSWORDS}


def call(api, method: str, user: str | None, url: str, **kw: Any):
    client, cookies = api
    return client.request(method, url, headers={"Cookie": cookies[user]} if user else {}, **kw)


def skill_of(api, collection: str, slug: str, user: str = "op") -> dict[str, Any]:
    body = call(api, "GET", user, f"{URL}?collection={collection}").json()
    return next(s for s in body["skills"] if s["slug"] == slug)


def doc_of(version: dict[str, Any], **changes: Any) -> dict[str, Any]:
    keys = ("name", "description", "button_text", "analysis", "tools", "body")
    return {**{k: version[k] for k in keys}, **changes}


def test_every_route_has_its_role() -> None:
    from api.auth import required_role_of

    routes = {
        (r.path, *sorted(r.methods)): {required_role_of(d.call) for d in r.dependant.dependencies} - {None}
        for r in build().routes
        if isinstance(r, APIRoute) and r.path.startswith(URL)
    }
    one = f"{URL}/{{skill_id}}"
    reads = {
        (URL, "GET"),
        (f"{URL}/options", "GET"),
        (f"{URL}/template", "GET"),
        (f"{URL}/export.zip", "GET"),
        (one, "GET"),
        (f"{one}/history", "GET"),
        (f"{one}/versions/{{number}}", "GET"),
        (f"{one}/export", "GET"),
    }
    writes = {
        (URL, "POST"),
        (f"{URL}/import", "POST"),
        (f"{URL}/order", "PUT"),
        (f"{one}/draft", "PUT"),
        (f"{one}/draft", "DELETE"),
        (f"{one}/publish", "POST"),
        (f"{one}/restore/{{number}}", "POST"),
        (f"{one}/archive", "POST"),
        (f"{one}/unarchive", "POST"),
        (one, "PATCH"),
        (f"{one}/copy", "POST"),
    }
    assert set(routes) == reads | writes
    for route, roles in routes.items():
        assert ("supervisor" in roles) == (route in writes), route


def test_users_read_and_supervisors_edit_publish_and_restore(api) -> None:
    assert call(api, "GET", None, URL).status_code == 401
    quick = call(api, "GET", "op", URL).json()
    assert quick["collection"] == "quick" and quick["limit"] == 10 and len(quick["skills"]) == 7
    library = call(api, "GET", "op", f"{URL}?collection=library").json()
    assert library["limit"] == 20 and set(library["folders"]) == {"Digital twin", "Plant checks", "Reports"}

    pulse = skill_of(api, "quick", "shift_pulse")
    one = f"{URL}/{pulse['id']}"
    body = skill_forms.FORMS["shift_pulse"].replace("**Next shift**", "**For the next shift**")
    draft = {"doc": doc_of(pulse["published"], body=body), "base_revision": pulse["revision"]}
    assert call(api, "PUT", "op", f"{one}/draft", json=draft).status_code == 403
    saved = call(api, "PUT", "sup", f"{one}/draft", json={**draft, "change_note": "Clearer heading."})
    assert saved.status_code == 200, saved.text
    assert saved.json()["draft"]["version"] == 2 and saved.json()["published"]["version"] == 1
    # A second editor who started from the old revision is told to reload.
    stale = call(api, "PUT", "adm", f"{one}/draft", json=draft)
    assert stale.status_code == 409 and "revision" in stale.json()["detail"]

    published = call(api, "POST", "sup", f"{one}/publish", json={"base_revision": saved.json()["revision"]})
    assert published.status_code == 200, published.text
    view = published.json()
    assert view["published"]["version"] == 2 and view["draft"] is None
    assert view["published"]["change_note"] == "Clearer heading." and view["published"]["published_by"] == "sup"

    history = call(api, "GET", "op", f"{one}/history").json()
    assert [(v["version"], v["status"]) for v in history["versions"]] == [(2, "published"), (1, "superseded")]
    first = call(api, "GET", "op", f"{one}/versions/1").json()
    assert first["body"] == skill_forms.FORMS["shift_pulse"].strip()
    assert call(api, "GET", "op", f"{one}/versions/9").status_code == 404

    restored = call(api, "POST", "sup", f"{one}/restore/1", json={"base_revision": view["revision"]}).json()
    assert restored["draft"]["version"] == 3 and restored["draft"]["body"] == first["body"]
    discarded = call(api, "DELETE", "sup", f"{one}/draft?base_revision={restored['revision']}")
    assert discarded.status_code == 200 and discarded.json()["draft"] is None


def test_refused_content_and_limits_answer_422(api) -> None:
    pulse = skill_of(api, "quick", "shift_pulse")
    one = f"{URL}/{pulse['id']}"
    twin_tool = {"doc": doc_of(pulse["published"], tools=["get_twin_snapshot"]), "base_revision": pulse["revision"]}
    refused = call(api, "PUT", "sup", f"{one}/draft", json=twin_tool)
    assert refused.status_code == 422 and "get_twin_snapshot" in refused.json()["detail"]
    unknown = {"doc": doc_of(pulse["published"], tools=["no_such_tool"]), "base_revision": pulse["revision"]}
    assert call(api, "PUT", "sup", f"{one}/draft", json=unknown).status_code == 422

    new = {
        "collection": "quick",
        "doc": {"name": "Coke check", "description": "", "button_text": "", "tools": [], "body": "Coke rate now?"},
        "publish": True,
    }
    for n in range(3):
        r = call(api, "POST", "sup", URL, json={**new, "doc": {**new["doc"], "name": f"Coke check {n}"}})
        assert r.status_code == 201, r.text
    assert r.json()["slug"] == "coke_check_2" and r.json()["published"]["version"] == 1
    full = call(api, "POST", "sup", URL, json=new)
    assert full.status_code == 422 and "10" in full.json()["detail"]
    assert call(api, "POST", "op", URL, json=new).status_code == 403


def test_quick_buttons_are_ordered_and_library_skills_moved_and_copied(api) -> None:
    quick = call(api, "GET", "op", URL).json()["skills"]
    ids = [s["id"] for s in quick]
    ordered = call(api, "PUT", "sup", f"{URL}/order", json={"ids": [ids[-1], *ids[:-1]]})
    assert ordered.status_code == 200, ordered.text
    assert [s["slug"] for s in ordered.json()["skills"]][:2] == ["trial_board", "shift_pulse"]

    brief = skill_of(api, "library", "twin_brief")
    moved = call(api, "PATCH", "sup", f"{URL}/{brief['id']}", json={"folder": "Shift", "base_revision": 1})
    assert moved.status_code == 200 and moved.json()["folder"] == "Shift"

    copied = call(api, "POST", "sup", f"{URL}/{quick[1]['id']}/copy", json={"collection": "library", "folder": "Mine"})
    assert copied.status_code == 201, copied.text
    assert copied.json()["slug"] == "thermal_watch_2" and copied.json()["folder"] == "Mine"
    assert copied.json()["draft"]["version"] == 1 and copied.json()["published"] is None

    archived = call(
        api, "POST", "sup", f"{URL}/{brief['id']}/archive", json={"base_revision": moved.json()["revision"]}
    )
    assert archived.status_code == 200 and archived.json()["archived_at"] is not None
    library = call(api, "GET", "op", f"{URL}?collection=library").json()
    assert "twin_brief" not in [s["slug"] for s in library["skills"]]
    assert [s["slug"] for s in library["archived"]] == ["twin_brief"]
    back = call(
        api, "POST", "sup", f"{URL}/{brief['id']}/unarchive", json={"base_revision": archived.json()["revision"]}
    )
    assert back.status_code == 200 and back.json()["archived_at"] is None


def test_skill_files_download_and_upload(api) -> None:
    pulse = skill_of(api, "library", "shift_pulse")
    r = call(api, "GET", "op", f"{URL}/{pulse['id']}/export")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/markdown")
    assert r.headers["content-disposition"] == 'attachment; filename="shift_pulse.md"'
    text = r.text
    assert text.startswith("---\n") and "slug: shift_pulse" in text and "folder: Plant checks" in text
    parsed = svc.from_markdown(text)
    assert parsed.doc.body == pulse["published"]["body"]

    # Upload the edited file: the skill of that slug gets a draft; nothing is published.
    edited = text.replace("**Next shift**", "**For the next shift**")
    assert call(api, "POST", "op", f"{URL}/import", json={"text": edited}).status_code == 403
    up = call(api, "POST", "sup", f"{URL}/import", json={"text": edited})
    assert up.status_code == 200, up.text
    assert up.json()["id"] == pulse["id"] and up.json()["draft"]["change_note"] == "Uploaded skill file."
    assert "**For the next shift**" in up.json()["draft"]["body"] and up.json()["published"]["version"] == 1
    draft_file = call(api, "GET", "op", f"{URL}/{pulse['id']}/export?version=2")
    assert draft_file.headers["content-disposition"] == 'attachment; filename="shift_pulse-v2.md"'

    bad = call(api, "POST", "sup", f"{URL}/import", json={"text": "no front matter"})
    assert bad.status_code == 422

    template = call(api, "GET", "op", f"{URL}/template")
    assert template.status_code == 200 and template.headers["content-type"].startswith("text/markdown")
    new = call(api, "POST", "sup", f"{URL}/import", json={"text": template.text, "folder": "Mine"})
    assert new.status_code == 200, new.text
    assert new.json()["slug"] == "my_kpi_summary" and new.json()["folder"] == "Mine" and new.json()["published"] is None

    archive = call(api, "GET", "op", f"{URL}/export.zip?collection=library&folder=Plant checks")
    assert archive.status_code == 200 and archive.headers["content-type"] == "application/zip"
    names = zipfile.ZipFile(io.BytesIO(archive.content)).namelist()
    assert len(names) == 7 and all(n.startswith("Plant-checks/") and n.endswith(".md") for n in names)


def test_the_editor_options(api) -> None:
    body = call(api, "GET", "op", f"{URL}/options").json()
    assert [a["key"] for a in body["analyses"]] == [key for key, _ in skill_forms.ANALYSES]
    assert body["limits"] == {"quick": 10, "library": 20}
    assert "get_twin_snapshot" not in body["plant_tools"] and "fetch_ml_data" in body["plant_tools"]
    assert {"shift_date", "shift_label", "date", "time"} <= set(body["variables"])
