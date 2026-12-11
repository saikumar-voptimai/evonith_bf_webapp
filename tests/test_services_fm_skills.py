"""FurnaceMind skills with versions (``services.fm_skills``, 12 Dec 2026): the defaults published once per collection,
the draft / published / superseded life of a version, the revision every change states, the limits of the two
collections, what a skill's text may hold, the skill files (front matter + body) and how a turn resolves a skill."""

from __future__ import annotations

import io
import zipfile
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from agents.furnacemind import skill_forms
from data.twin.models import AuditLog, FmSkillVersion
from data.twin.repositories import Actor, NotFound
from services import fm_skills as svc
from tests.test_api_furnacemind import sqlite_store

SUP = Actor("sup", "supervisor")
ADM = Actor("adm", "admin")
T0 = datetime(2026, 12, 12, 6, 0, tzinfo=UTC)


@pytest.fixture()
def store(tmp_path):
    twin = sqlite_store(tmp_path / "twin.db")
    yield twin
    twin.dispose()


def audit_actions(store) -> list[str]:
    with store.sessions() as session:
        return [r.action for r in session.scalars(select(AuditLog).order_by(AuditLog.id))]


def by_slug(store, collection: str, slug: str) -> svc.SkillView:
    return next(s for s in svc.list_skills(store, collection).skills if s.slug == slug)


def doc(**changes) -> svc.SkillDoc:
    base = {"name": "Daily KPI", "description": "KPIs of the day", "tools": ["fetch_ml_data"], "body": "Sum up {date}."}
    return svc.SkillDoc(**{**base, **changes})


def new(store, collection="library", actor=SUP, **changes) -> svc.SkillView:
    return svc.create_skill(store, actor, svc.SkillCreate(collection=collection, doc=doc(**changes), folder="Reports"))


# ------------------------------------------------------------------------------------------------------ defaults


def test_the_defaults_are_published_once_per_collection(store) -> None:
    quick = svc.list_skills(store, "quick")
    assert [s.slug for s in quick.skills] == [k for k, _ in skill_forms.ANALYSES]
    assert all(s.published is not None and s.published.version == 1 and s.draft is None for s in quick.skills)
    assert [s.position for s in quick.skills] == [10, 20, 30, 40, 50, 60, 70]
    pulse = quick.skills[0].published
    assert (
        pulse is not None and pulse.analysis == "shift_pulse" and pulse.body == skill_forms.FORMS["shift_pulse"].strip()
    )
    assert pulse.button_text == "Shift Pulse: {shift_date}, Shift {shift_label} against the week before"
    library = svc.list_skills(store, "library")
    assert len(library.skills) == 10 and library.limit == 20
    assert library.folders == ["Digital twin", "Plant checks", "Reports"]
    assert {s.slug for s in library.skills if s.folder == "Reports"} == {"handover_note", "daily_kpi_summary"}
    assert svc.ensure_defaults(store) == []  # idempotent
    assert audit_actions(store) == ["fm.skill.seed", "fm.skill.seed"]


def test_a_collection_emptied_by_hand_is_not_seeded_again(store) -> None:
    for skill in svc.list_skills(store, "quick").skills:
        svc.archive(store, SUP, skill.id, svc.SkillChange(base_revision=skill.revision))
    assert svc.list_skills(store, "quick").skills == []
    assert len(svc.list_skills(store, "quick").archived) == 7


def test_every_default_passes_its_own_checks() -> None:
    for collection in svc.COLLECTIONS:
        for slug, _folder, content in svc.default_skills(collection):
            assert svc.problems(collection, content) == [], slug


# ------------------------------------------------------------------------------------------------------ versions


def test_a_draft_is_edited_in_place_and_published_over_the_last_version(store) -> None:
    skill = new(store)
    assert skill.slug == "daily_kpi" and skill.draft is not None and skill.published is None
    assert skill.draft.version == 1 and skill.revision == 1
    first = svc.publish(store, ADM, skill.id, svc.SkillChange(base_revision=1, change_note="First issue"))
    assert first.published is not None and first.published.version == 1 and first.draft is None
    assert first.published.published_by == "adm" and first.published.change_note == "First issue"

    edited = svc.save_draft(
        store, SUP, skill.id, svc.DraftSave(doc=doc(body="Sum up {date}, briefly."), base_revision=first.revision)
    )
    assert edited.draft is not None and edited.draft.version == 2
    again = svc.save_draft(
        store, SUP, skill.id, svc.DraftSave(doc=doc(body="Sum up {date} in 3 lines."), base_revision=edited.revision)
    )
    assert again.draft is not None and again.draft.version == 2 and again.draft.body == "Sum up {date} in 3 lines."
    assert again.published is not None and again.published.body == "Sum up {date}."  # operators keep the old text

    second = svc.publish(store, SUP, skill.id, svc.SkillChange(base_revision=again.revision))
    assert second.published is not None and second.published.version == 2 and second.draft is None
    states = [(v.version, v.status) for v in svc.history(store, skill.id).versions]
    assert states == [(2, "published"), (1, "superseded")]
    assert audit_actions(store)[-5:] == [
        "fm.skill.create",
        "fm.skill.publish",
        "fm.skill.save",
        "fm.skill.save",
        "fm.skill.publish",
    ]


def test_a_change_from_an_old_revision_is_refused(store) -> None:
    skill = new(store)
    svc.save_draft(store, SUP, skill.id, svc.DraftSave(doc=doc(body="Another {date}."), base_revision=1))
    with pytest.raises(svc.SkillConflict, match="changed since you opened it"):
        svc.save_draft(store, ADM, skill.id, svc.DraftSave(doc=doc(body="Mine {date}."), base_revision=1))


def test_a_draft_back_at_the_published_text_goes_and_restore_brings_an_old_text_back(store) -> None:
    skill = new(store)
    pub = svc.publish(store, SUP, skill.id, svc.SkillChange(base_revision=1))
    changed = svc.save_draft(store, SUP, skill.id, svc.DraftSave(doc=doc(body="Changed {date}."), base_revision=2))
    assert changed.draft is not None
    back = svc.save_draft(store, SUP, skill.id, svc.DraftSave(doc=doc(), base_revision=changed.revision))
    assert back.draft is None and back.published == pub.published
    v2 = svc.save_draft(store, SUP, skill.id, svc.DraftSave(doc=doc(body="V2 {date}."), base_revision=back.revision))
    v2 = svc.publish(store, SUP, skill.id, svc.SkillChange(base_revision=v2.revision))
    restored = svc.restore(store, SUP, skill.id, 1, svc.SkillChange(base_revision=v2.revision))
    assert restored.draft is not None and restored.draft.version == 3 and restored.draft.body == "Sum up {date}."
    assert restored.draft.change_note == "Restored from version 1."
    discarded = svc.discard_draft(store, SUP, skill.id, svc.SkillChange(base_revision=restored.revision))
    assert discarded.draft is None and discarded.published is not None and discarded.published.version == 2


def test_nothing_to_publish_or_discard(store) -> None:
    skill = svc.list_skills(store, "quick").skills[0]
    with pytest.raises(svc.SkillError, match="no draft to publish"):
        svc.publish(store, SUP, skill.id, svc.SkillChange(base_revision=skill.revision))
    with pytest.raises(svc.SkillError, match="no draft to discard"):
        svc.discard_draft(store, SUP, skill.id, svc.SkillChange(base_revision=skill.revision))


# ------------------------------------------------------------------------------------------------------ limits


def test_ten_quick_buttons_and_twenty_library_skills_at_most(store) -> None:
    for n in range(3):
        new(store, "quick", name=f"Button {n}", body="Show me {date}.")
    with pytest.raises(svc.SkillLimit, match="At most 10 quick buttons"):
        new(store, "quick", name="Eleventh", body="Too many.")
    for n in range(10):
        new(store, "library", name=f"Skill {n}")
    with pytest.raises(svc.SkillLimit, match="At most 20 library skills"):
        new(store, "library", name="Twenty-first")
    first = svc.list_skills(store, "quick").skills[0]
    svc.archive(store, SUP, first.id, svc.SkillChange(base_revision=first.revision))
    added = new(store, "quick", name="Now there is room", body="Hello.")
    assert added.position == 110
    archived = svc.list_skills(store, "quick").archived[0]
    with pytest.raises(svc.SkillLimit):
        svc.unarchive(store, SUP, archived.id, svc.SkillChange(base_revision=archived.revision))


def test_slugs_are_free_again_after_an_archive_and_taken_ones_get_a_number(store) -> None:
    a = new(store)
    b = new(store)
    assert (a.slug, b.slug) == ("daily_kpi", "daily_kpi_2")
    svc.archive(store, SUP, a.id, svc.SkillChange(base_revision=a.revision))
    c = new(store)
    assert c.slug == "daily_kpi"
    archived = svc.get_skill(store, a.id)
    with pytest.raises(svc.SkillError, match="holds the slug"):
        svc.unarchive(store, SUP, a.id, svc.SkillChange(base_revision=archived.revision))


def test_quick_buttons_are_reordered_and_library_skills_moved(store) -> None:
    quick = svc.list_skills(store, "quick").skills
    ids = [s.id for s in reversed(quick)]
    reordered = svc.reorder(store, SUP, svc.SkillOrder(ids=ids))
    assert [s.slug for s in reordered.skills] == [s.slug for s in reversed(quick)]
    with pytest.raises(svc.SkillConflict):
        svc.reorder(store, SUP, svc.SkillOrder(ids=ids[:-1]))
    skill = new(store)
    moved = svc.move(store, SUP, skill.id, svc.SkillMove(folder=" Night / reports ", base_revision=skill.revision))
    assert moved.folder == "Night reports"
    with pytest.raises(svc.SkillError, match="Only library skills"):
        svc.move(store, SUP, quick[0].id, svc.SkillMove(folder="X", base_revision=1))


def test_copy_between_the_collections(store) -> None:
    pulse = by_slug(store, "library", "shift_pulse")
    with pytest.raises(svc.SkillLimit):  # the quick buttons are 7 + 3 below
        for n in range(4):
            new(store, "quick", name=f"B{n}", body="Hi.")
    quick = svc.list_skills(store, "quick").skills[0]
    svc.archive(store, SUP, quick.id, svc.SkillChange(base_revision=quick.revision))
    copy = svc.copy_to(store, SUP, pulse.id, svc.SkillCopy(collection="quick"))
    assert copy.collection == "quick" and copy.draft is not None and copy.published is None
    assert copy.draft.body == pulse.published.body and copy.draft.change_note == "Copied from the library, version 1."
    twin = next(s for s in svc.list_skills(store, "library").skills if s.slug == "twin_brief")
    with pytest.raises(svc.SkillError):  # its tools are the twin's
        svc.copy_to(store, SUP, twin.id, svc.SkillCopy(collection="quick"))


# ------------------------------------------------------------------------------------------------------ checks


@pytest.mark.parametrize(
    ("collection", "changes", "message"),
    [
        ("quick", {"tools": ["get_twin_snapshot"]}, "A quick button uses plant-data tools only"),
        ("library", {"analysis": "thermal_watch", "tools": ["get_transit"]}, "skill with a plant analysis"),
        ("library", {"body": ""}, "needs its question in the body"),
        ("library", {"body": "Explain the STRATA result."}, "never name a method or a model: STRATA"),
        ("library", {"description": "Kalman filter view"}, "Kalman"),
        ("library", {"body": "From {shiftdate}."}, r"Unknown variable \{shiftdate\}"),
        ("library", {"body": "Shift {shift} only."}, r"Unknown variable \{shift\}"),
    ],
)
def test_what_a_skill_may_not_hold(store, collection, changes, message) -> None:
    with pytest.raises(svc.SkillError, match=message):
        new(store, collection, **changes)


def test_an_analysis_may_use_its_own_variables_and_unknown_tools_or_analyses_are_refused() -> None:
    assert svc.problems("library", doc(analysis="shift_pulse", body="**Shift {shift}** ({status})")) == []
    with pytest.raises(ValidationError, match="unknown tools"):
        doc(tools=["rm_rf"])
    with pytest.raises(ValidationError, match="unknown analysis"):
        doc(analysis="optimise")


# ------------------------------------------------------------------------------------------------------- files


def test_a_skill_file_round_trips(store) -> None:
    pulse = by_slug(store, "library", "shift_pulse")
    assert pulse.published is not None
    text = svc.to_markdown(pulse, pulse.published)
    assert text.startswith("---\nname: Shift Pulse\nslug: shift_pulse\ncollection: library\nfolder: Plant checks\n")
    parsed = svc.from_markdown(text)
    assert (parsed.slug, parsed.collection, parsed.folder) == ("shift_pulse", "library", "Plant checks")
    assert parsed.doc == svc._doc_of(store.fm_skills.version(pulse.id, 1))


def test_the_template_is_a_valid_library_skill() -> None:
    parsed = svc.from_markdown(svc.template_markdown())
    assert parsed.slug == "my_kpi_summary" and parsed.collection == "library" and parsed.folder == "Reports"
    assert parsed.doc.name == "My KPI summary"
    assert parsed.doc.tools == ["fetch_online_data", "execute_python_plot"]
    assert svc.problems("library", parsed.doc) == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("Just a body", "starts with a header"),
        ("---\nname: [\n---\nbody", "not valid YAML"),
        ("---\n- a\n---\nbody", "key: value"),
        ("---\nname: X\ncolour: red\n---\nbody", "Unknown header keys: colour"),
        ("---\nname: X\ncollection: chat\n---\nbody", "quick or library"),
        ("---\nname: X\nslug: Bad Slug\n---\nbody", "slug is 2-64"),
        ("---\nname: X\ntools: [nope]\n---\nbody", "unknown tools"),
    ],
)
def test_bad_skill_files(text, message) -> None:
    with pytest.raises(svc.SkillError, match=message):
        svc.from_markdown(text)


def test_an_upload_updates_the_draft_of_its_slug_or_adds_a_skill(store) -> None:
    pulse = by_slug(store, "library", "shift_pulse")
    assert pulse.published is not None
    text = svc.to_markdown(pulse, pulse.published).replace("one line: how the shift ran", "one line: how it ran")
    updated = svc.import_file(store, SUP, svc.SkillImport(text=text))
    assert updated.id == pulse.id and updated.draft is not None and updated.draft.version == 2
    assert "one line: how it ran" in updated.draft.body and updated.draft.change_note == "Uploaded skill file."
    template = svc.template_markdown().replace("slug: my_kpi_summary", "slug: night_kpis")
    fresh = svc.import_file(store, SUP, svc.SkillImport(text=template, folder="Shift reports"))
    assert (fresh.slug, fresh.folder, fresh.published) == ("night_kpis", "Shift reports", None)
    assert fresh.draft is not None and fresh.draft.version == 1
    kpis = by_slug(store, "library", "daily_kpi_summary")
    same = svc.import_file(store, SUP, svc.SkillImport(text=svc.to_markdown(kpis, kpis.published)))
    assert same.slug == "daily_kpi_summary" and same.draft is None  # the published text: nothing to keep as a draft
    as_quick = svc.import_file(
        store, SUP, svc.SkillImport(text=text.replace("collection: library", "collection: quick"))
    )
    assert as_quick.collection == "quick" and as_quick.draft is not None


def test_a_collection_exports_as_a_zip_of_files(store) -> None:
    name, data = svc.export_zip(store, "library")
    assert name == "furnacemind-library.zip"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = sorted(archive.namelist())
        assert "Plant-checks/shift_pulse.md" in names and "Reports/handover_note.md" in names and len(names) == 10
        assert svc.from_markdown(archive.read("Digital-twin/twin_brief.md").decode()).slug == "twin_brief"
    name, data = svc.export_zip(store, "library", folder="Reports")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert sorted(archive.namelist()) == ["Reports/daily_kpi_summary.md", "Reports/handover_note.md"]


# --------------------------------------------------------------------------------------------------------- run


def test_a_store_is_ready_once_it_holds_the_skill_tables(store, tmp_path, monkeypatch) -> None:
    from data.twin.models import FmSkill

    assert svc.ready(store)
    old = sqlite_store(tmp_path / "old.db")
    try:
        FmSkillVersion.__table__.drop(old.engine)
        FmSkill.__table__.drop(old.engine)
        assert not svc.ready(old)
        FmSkill.__table__.create(old.engine)  # the release migrates: asked again after READY_RECHECK_S
        FmSkillVersion.__table__.create(old.engine)
        assert not svc.ready(old)
        monkeypatch.setattr(svc, "READY_RECHECK_S", 0.0)
        assert svc.ready(old)
    finally:
        old.dispose()


def test_a_turn_resolves_the_published_a_pinned_or_the_draft_version(store) -> None:
    skill = new(store)
    with pytest.raises(NotFound, match="has no published version"):
        svc.resolve(store, "library", "daily_kpi")
    svc.publish(store, SUP, skill.id, svc.SkillChange(base_revision=1))
    svc.save_draft(store, SUP, skill.id, svc.DraftSave(doc=doc(body="Draft {date}."), base_revision=2))
    assert svc.resolve(store, "library", "daily_kpi").body == "Sum up {date}."
    assert svc.resolve(store, "library", "daily_kpi", draft=True).body == "Draft {date}."
    assert svc.resolve(store, "library", "daily_kpi", 2).body == "Draft {date}."
    resolved = svc.resolve(store, "library", "daily_kpi", 1)
    values = svc.values_for(None, datetime(2026, 12, 12, 1, 0, tzinfo=UTC))
    assert resolved.render(values) == "Sum up 2026-12-12." and resolved.display(values) == "Daily KPI"
    with pytest.raises(NotFound):
        svc.resolve(store, "library", "no_such_skill")


def test_which_skills_run_under_the_skill_rules(store) -> None:
    library = {s.slug: svc.resolve(store, "library", s.slug) for s in svc.list_skills(store, "library").skills}
    assert library["shift_pulse"].guarded and library["daily_kpi_summary"].guarded
    assert not library["twin_brief"].guarded
    assert all(b.guarded for b in svc.quick_buttons(store))
    assert [b.slug for b in svc.quick_buttons(store)] == [b.slug for b in svc.builtin_buttons()]


def test_values_carry_the_shift_and_the_ist_time() -> None:
    values = svc.values_for((datetime(2026, 12, 11).date(), "B"), T0 + timedelta(hours=10))
    assert values == {"date": "2026-12-12", "time": "21:30", "shift_date": "2026-12-11", "shift_label": "B"}


def test_published_versions_keep_their_text(store) -> None:
    pulse = svc.list_skills(store, "quick").skills[0]
    with store.sessions() as session:
        row = session.scalars(select(FmSkillVersion).where(FmSkillVersion.version == 1)).first()
        assert row is not None and row.status == "published"
    history = svc.history(store, pulse.id)
    assert [v.version for v in history.versions] == [1]
    assert svc.version(store, pulse.id, 1).content_hash == svc.content_hash(svc._doc_of(row))
    with pytest.raises(NotFound):
        svc.version(store, pulse.id, 9)
