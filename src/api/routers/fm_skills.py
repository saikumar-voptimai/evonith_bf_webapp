"""FurnaceMind skills with versions (``services.fm_skills``, 12 Dec 2026): the chat's quick buttons and the library
of the scheduled jobs, their versions and their files.

A skill is a header (name, description, button text, an optional plant analysis, the tools it may use) and a Markdown
body. Two collections: ``quick`` (the buttons above the chat input, at most 10, in their order) and ``library`` (what
scheduled jobs run, at most 20, in folders). Each skill has at most one draft and one published version; publishing
supersedes the version before, and an old version comes back as a draft (``restore``). Every change states the
skill's ``base_revision`` (409 when it moved on) and writes its audit row (``fm.skill.*``).

Every signed-in user reads the skills, their history and their files; a supervisor or an administrator writes them.
Files are YAML front matter and the body (``GET .../export``, ``GET /template``, ``GET /export.zip``); an upload sends
the file's text as JSON (``POST /import``): a file whose slug is in the collection becomes that skill's draft, any
other a new skill. Times are UTC.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, Request, Response

from api.auth import auth_state, client_address, require_role
from api.errors import ApiError
from api.store import fm_skill_store
from data.twin.repositories import Actor, NotFound, TwinStore
from services import fm_skills as svc

router = APIRouter(prefix="/api/fm/skill-files", tags=["furnacemind"], dependencies=[Depends(require_role("user"))])
SUPERVISOR = [Depends(require_role("supervisor"))]

SkillId = Annotated[str, Path(pattern=r"^[0-9a-fA-F-]{32,36}$", description="Skill id (UUID)")]
Collection = Annotated[svc.Collection, Query(description="quick: the chat's buttons; library: the jobs' skills")]

MARKDOWN = {200: {"content": {"text/markdown": {}}, "description": "The skill file (front matter, then the body)"}}


def _actor(request: Request) -> Actor:
    principal = request.state.principal
    return Actor(
        name=principal.username,
        role=principal.role,
        client_ip=client_address(request, auth_state(request).settings.trusted_proxy_set),
    )


def _call(fn, *args, **kw):
    """Run a service call with its errors as problems: 404, 409 (a revision moved on), 422 (refused content)."""
    try:
        return fn(*args, **kw)
    except NotFound as exc:
        raise ApiError(404, str(exc)) from exc
    except svc.SkillConflict as exc:
        raise ApiError(409, str(exc)) from exc
    except svc.SkillError as exc:
        raise ApiError(422, str(exc)) from exc


def _attachment(body: str | bytes, name: str, media_type: str) -> Response:
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name) or "skill.md"
    return Response(
        body,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{safe}"', "Cache-Control": "no-store"},
    )


# --------------------------------------------------------------------------------------------------------- reads


@router.get("", response_model=svc.SkillList, summary="Skills of a collection")
def list_skill_files(
    store: Annotated[TwinStore, Depends(fm_skill_store)], collection: Collection = "quick"
) -> svc.SkillList:
    """The collection's live skills (quick buttons in their order, the library by folder) with their published and
    draft versions, and the archived ones. The defaults are written the first time a collection is read."""
    return _call(svc.list_skills, store, collection)


@router.get("/options", response_model=svc.SkillOptions, summary="Analyses, variables, tools and limits of the editor")
def skill_file_options() -> svc.SkillOptions:
    return svc.options()


@router.get("/template", response_class=Response, responses=MARKDOWN, summary="A blank skill file, commented")
def skill_file_template() -> Response:
    return _attachment(svc.template_markdown(), "furnacemind-skill-template.md", "text/markdown; charset=utf-8")


@router.get(
    "/export.zip",
    response_class=Response,
    responses={200: {"content": {"application/zip": {}}, "description": "One file per live skill, in folders"}},
    summary="The skill files of a collection or a library folder",
)
def export_skill_files(
    store: Annotated[TwinStore, Depends(fm_skill_store)],
    collection: Collection = "library",
    folder: Annotated[str | None, Query(max_length=svc.FOLDER_CHARS, description="Library folder")] = None,
) -> Response:
    name, data = _call(svc.export_zip, store, collection, folder)
    return _attachment(data, name, "application/zip")


@router.get("/{skill_id}", response_model=svc.SkillView, summary="One skill")
def get_skill_file(skill_id: SkillId, store: Annotated[TwinStore, Depends(fm_skill_store)]) -> svc.SkillView:
    return _call(svc.get_skill, store, skill_id)


@router.get("/{skill_id}/history", response_model=svc.SkillHistory, summary="Every version of a skill")
def skill_history(skill_id: SkillId, store: Annotated[TwinStore, Depends(fm_skill_store)]) -> svc.SkillHistory:
    return _call(svc.history, store, skill_id)


@router.get("/{skill_id}/versions/{number}", response_model=svc.VersionView, summary="One version of a skill")
def skill_version(
    skill_id: SkillId, number: Annotated[int, Path(ge=1)], store: Annotated[TwinStore, Depends(fm_skill_store)]
) -> svc.VersionView:
    return _call(svc.version, store, skill_id, number)


@router.get("/{skill_id}/export", response_class=Response, responses=MARKDOWN, summary="A skill's file")
def export_skill_file(
    skill_id: SkillId,
    store: Annotated[TwinStore, Depends(fm_skill_store)],
    number: Annotated[
        int | None, Query(alias="version", ge=1, description="Default: the published, else the draft")
    ] = None,
) -> Response:
    skill = _call(svc.get_skill, store, skill_id)
    row = _call(svc.version, store, skill_id, number) if number else (skill.published or skill.draft)
    if row is None:
        raise ApiError(404, f"The skill {skill.slug} has no version to download.")
    suffix = "" if row.status == "published" else f"-v{row.version}"
    return _attachment(svc.to_markdown(skill, row), f"{skill.slug}{suffix}.md", "text/markdown; charset=utf-8")


# -------------------------------------------------------------------------------------------------------- writes


@router.post(
    "", response_model=svc.SkillView, status_code=201, dependencies=SUPERVISOR, summary="Create a skill (supervisor)"
)
def create_skill_file(
    body: svc.SkillCreate, request: Request, store: Annotated[TwinStore, Depends(fm_skill_store)]
) -> svc.SkillView:
    """Its first version is a draft, or published at once with ``publish``. Refused (422) when the collection is
    full; a slug in use gets a number."""
    return _call(svc.create_skill, store, _actor(request), body)


@router.post(
    "/import", response_model=svc.SkillView, dependencies=SUPERVISOR, summary="Upload a skill file (supervisor)"
)
def import_skill_file(
    body: svc.SkillImport, request: Request, store: Annotated[TwinStore, Depends(fm_skill_store)]
) -> svc.SkillView:
    """The file's text (the browser reads it): its slug in the collection → that skill's draft; else a new skill
    (draft). Nothing is published."""
    return _call(svc.import_file, store, _actor(request), body)


@router.put("/order", response_model=svc.SkillList, dependencies=SUPERVISOR, summary="Order the quick buttons")
def order_quick_buttons(
    body: svc.SkillOrder, request: Request, store: Annotated[TwinStore, Depends(fm_skill_store)]
) -> svc.SkillList:
    return _call(svc.reorder, store, _actor(request), body)


@router.put("/{skill_id}/draft", response_model=svc.SkillView, dependencies=SUPERVISOR, summary="Save the draft")
def save_skill_draft(
    skill_id: SkillId, body: svc.DraftSave, request: Request, store: Annotated[TwinStore, Depends(fm_skill_store)]
) -> svc.SkillView:
    """Made when there is none (the next version number), else changed in place. A draft equal to the published
    version is dropped."""
    return _call(svc.save_draft, store, _actor(request), skill_id, body)


@router.delete("/{skill_id}/draft", response_model=svc.SkillView, dependencies=SUPERVISOR, summary="Discard the draft")
def discard_skill_draft(
    skill_id: SkillId,
    request: Request,
    store: Annotated[TwinStore, Depends(fm_skill_store)],
    base_revision: Annotated[int, Query(ge=1)],
) -> svc.SkillView:
    return _call(svc.discard_draft, store, _actor(request), skill_id, svc.SkillChange(base_revision=base_revision))


@router.post("/{skill_id}/publish", response_model=svc.SkillView, dependencies=SUPERVISOR, summary="Publish the draft")
def publish_skill(
    skill_id: SkillId, body: svc.SkillChange, request: Request, store: Annotated[TwinStore, Depends(fm_skill_store)]
) -> svc.SkillView:
    """The draft becomes the version in use; the version before is kept as superseded."""
    return _call(svc.publish, store, _actor(request), skill_id, body)


@router.post(
    "/{skill_id}/restore/{number}",
    response_model=svc.SkillView,
    dependencies=SUPERVISOR,
    summary="An old version as the draft",
)
def restore_skill_version(
    skill_id: SkillId,
    number: Annotated[int, Path(ge=1)],
    body: svc.SkillChange,
    request: Request,
    store: Annotated[TwinStore, Depends(fm_skill_store)],
) -> svc.SkillView:
    return _call(svc.restore, store, _actor(request), skill_id, number, body)


@router.post("/{skill_id}/archive", response_model=svc.SkillView, dependencies=SUPERVISOR, summary="Archive a skill")
def archive_skill(
    skill_id: SkillId, body: svc.SkillChange, request: Request, store: Annotated[TwinStore, Depends(fm_skill_store)]
) -> svc.SkillView:
    """Frees its place in the collection and its slug; refused while a scheduled job runs it."""
    return _call(svc.archive, store, _actor(request), skill_id, body)


@router.post(
    "/{skill_id}/unarchive", response_model=svc.SkillView, dependencies=SUPERVISOR, summary="Bring a skill back"
)
def unarchive_skill(
    skill_id: SkillId, body: svc.SkillChange, request: Request, store: Annotated[TwinStore, Depends(fm_skill_store)]
) -> svc.SkillView:
    return _call(svc.unarchive, store, _actor(request), skill_id, body)


@router.patch("/{skill_id}", response_model=svc.SkillView, dependencies=SUPERVISOR, summary="Move to a folder")
def move_skill(
    skill_id: SkillId, body: svc.SkillMove, request: Request, store: Annotated[TwinStore, Depends(fm_skill_store)]
) -> svc.SkillView:
    return _call(svc.move, store, _actor(request), skill_id, body)


@router.post(
    "/{skill_id}/copy",
    response_model=svc.SkillView,
    status_code=201,
    dependencies=SUPERVISOR,
    summary="Copy to the other collection",
)
def copy_skill(
    skill_id: SkillId, body: svc.SkillCopy, request: Request, store: Annotated[TwinStore, Depends(fm_skill_store)]
) -> svc.SkillView:
    """A new skill in ``collection`` whose draft is the source's published version (else its draft)."""
    return _call(svc.copy_to, store, _actor(request), skill_id, body)
