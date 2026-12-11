"""Scheduled FurnaceMind tasks (``services.fm_tasks``, 11 Dec 2026): list, create, change, delete, run on request,
and read each run's answer.

A task asks FurnaceMind something on a schedule (IST): an instruction, a quick skill, or both, with the tools it may
use. The worker runs it (job ``fm.task``) as a FurnaceMind conversation of the task's owner; the runs list here, each
with its answer. Every signed-in user reads the tasks and the answers; a supervisor creates tasks and runs them, and
changes or deletes their own (an administrator any). Saves and deletes are audited (``fm.task.save``,
``fm.task.delete``). Follow a run with the ``job.progress`` / ``job.done`` events of kind ``fm.task``. Times are UTC.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, Request, Response
from pydantic import BaseModel, Field

from api.auth import auth_state, client_address, require_role
from api.errors import ApiError
from api.live import job_store
from api.store import twin_store
from data.twin.repositories import Actor, NotFound, TwinStore
from services import fm_tasks as svc
from services import furnacemind as fm
from services.auth import Principal
from services.jobs import JobRecord, JobStore

router = APIRouter(prefix="/api/fm/tasks", tags=["furnacemind"], dependencies=[Depends(require_role("user"))])
SUPERVISOR = [Depends(require_role("supervisor"))]

TaskId = Annotated[str, Path(description="Task id (UUID)")]


class TaskRunStarted(BaseModel):
    run: svc.TaskRunView
    job: JobRecord | None = Field(None, description="The worker's job of the run")


class TaskRunDetail(BaseModel):
    run: svc.TaskRunView
    task_name: str
    instruction: str = Field("", description="The instruction as the run asked it")
    skill: str | None = Field(None, description="The quick skill the run started with")
    tools: list[str] = Field(default_factory=list, description="Tools the run was offered")
    conversation: fm.FmConversation | None = Field(None, description="The answer; null before the run has one")
    can_continue: bool = Field(False, description="The signed-in user owns the conversation and may ask a follow-up")


def _principal(request: Request) -> Principal:
    return request.state.principal


def _actor(request: Request) -> Actor:
    principal = _principal(request)
    return Actor(
        name=principal.username,
        role=principal.role,
        client_ip=client_address(request, auth_state(request).settings.trusted_proxy_set),
    )


def _skill_slugs() -> list[str] | None:
    """Slugs of the active quick skills; None when the skill stack cannot load (the save then skips the check)."""
    try:
        return [s.slug for s in fm.list_skills().skills]
    except Exception:  # noqa: BLE001 - the skill registry needs the agent stack; the worker reports a bad slug
        return None


@router.get("/options", response_model=svc.TaskOptions, summary="Tools, schedules and templates of the run form")
def options() -> svc.TaskOptions:
    """The tools a task may use (grouped; which a quick skill's turn may use), schedule presets, task templates and
    reasoning levels. The quick skills are ``GET /api/fm/skills``."""
    return svc.options()


@router.get("", response_model=list[svc.TaskView], summary="Scheduled FurnaceMind tasks")
def list_tasks(store: Annotated[TwinStore, Depends(twin_store)]) -> list[svc.TaskView]:
    """Every task, by name, with its schedule in words, its next slot and its newest run."""
    return svc.list_tasks(store)


@router.post("", response_model=svc.TaskView, status_code=201, summary="Create a task", dependencies=SUPERVISOR)
def create_task(body: svc.TaskSave, request: Request, store: Annotated[TwinStore, Depends(twin_store)]) -> svc.TaskView:
    try:
        return svc.save_task(
            store, _actor(request), body, owner_id=_principal(request).user_id, known_skills=_skill_slugs()
        )
    except svc.TaskError as exc:
        raise ApiError(422, str(exc)) from exc


@router.get("/runs/{run_id}", response_model=TaskRunDetail, summary="A run and its answer")
def get_run(
    run_id: Annotated[int, Path(ge=1, description="Run id")],
    request: Request,
    store: Annotated[TwinStore, Depends(twin_store)],
) -> TaskRunDetail:
    """The run, the task as it ran, and the FurnaceMind conversation with the answer (charts, dataset previews)."""
    try:
        run, conversation = svc.run_detail(store, run_id)
    except NotFound as exc:
        raise ApiError(404, "No run with this id.") from exc
    task = store.fm_tasks.get(run.task_id)
    ran = dict((store.fm_tasks.run(run_id).meta or {}).get("task") or {})  # type: ignore[union-attr]
    return TaskRunDetail(
        run=run,
        task_name=str(ran.get("name") or (task.name if task else "")),
        instruction=str(ran.get("instruction") or ""),
        skill=ran.get("skill"),
        tools=list(ran.get("tools") or []),
        conversation=conversation,
        can_continue=conversation is not None and conversation.owner == _principal(request).username,
    )


@router.get("/{task_id}", response_model=svc.TaskView, summary="A task")
def get_task(task_id: TaskId, store: Annotated[TwinStore, Depends(twin_store)]) -> svc.TaskView:
    try:
        return svc.get_task(store, task_id)
    except NotFound as exc:
        raise ApiError(404, "No FurnaceMind task with this id.") from exc


@router.put("/{task_id}", response_model=svc.TaskView, summary="Change a task", dependencies=SUPERVISOR)
def update_task(
    task_id: TaskId, body: svc.TaskSave, request: Request, store: Annotated[TwinStore, Depends(twin_store)]
) -> svc.TaskView:
    """The owner or an administrator; the next slot is computed again from now."""
    try:
        return svc.save_task(store, _actor(request), body, task_id=task_id, known_skills=_skill_slugs())
    except NotFound as exc:
        raise ApiError(404, "No FurnaceMind task with this id that you may change.") from exc
    except svc.TaskError as exc:
        raise ApiError(422, str(exc)) from exc


@router.delete("/{task_id}", status_code=204, summary="Delete a task", dependencies=SUPERVISOR)
def delete_task(task_id: TaskId, request: Request, store: Annotated[TwinStore, Depends(twin_store)]) -> Response:
    """The owner or an administrator. The runs go with the task; their conversations stay with their owner."""
    try:
        svc.delete_task(store, _actor(request), task_id)
    except NotFound as exc:
        raise ApiError(404, "No FurnaceMind task with this id that you may change.") from exc
    return Response(status_code=204)


@router.get("/{task_id}/runs", response_model=list[svc.TaskRunView], summary="Runs of a task")
def list_runs(
    task_id: TaskId,
    store: Annotated[TwinStore, Depends(twin_store)],
    limit: Annotated[int, Query(ge=1, le=100, description="Runs, count")] = svc.RUNS_SHOWN,
) -> list[svc.TaskRunView]:
    """Newest first, the skipped slots included."""
    if store.fm_tasks.get(task_id) is None:
        raise ApiError(404, "No FurnaceMind task with this id.")
    return [svc.run_view(r) for r in store.fm_tasks.runs(task_id, limit=limit)]


@router.post(
    "/{task_id}/runs",
    response_model=TaskRunStarted,
    status_code=202,
    summary="Run a task now",
    dependencies=SUPERVISOR,
)
async def run_now(
    task_id: TaskId,
    request: Request,
    store: Annotated[TwinStore, Depends(twin_store)],
    jobs: Annotated[JobStore, Depends(job_store)],
) -> TaskRunStarted:
    """Queue a run for the worker (job ``fm.task``); 409 while the task's previous run has not ended."""
    try:
        run = svc.request_run(store, task_id, _principal(request).username)
    except NotFound as exc:
        raise ApiError(404, "No FurnaceMind task with this id.") from exc
    except svc.TaskBusy as exc:
        raise ApiError(409, "The task's previous run has not ended yet.") from exc
    try:
        record, _duplicate = await jobs.submit(svc.JOB_KIND, {"run_id": run.id}, _principal(request).username)
    except Exception as exc:
        store.fm_tasks.update_run(run.id, status="failed", error=f"The job could not be queued: {exc}")
        raise ApiError(503, "The job queue did not take the run.") from exc
    updated = store.fm_tasks.update_run(run.id, job_id=record.id) or run
    return TaskRunStarted(run=svc.run_view(updated), job=record)
