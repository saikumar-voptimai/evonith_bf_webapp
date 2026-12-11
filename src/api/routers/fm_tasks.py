"""Scheduled FurnaceMind jobs (``services.fm_tasks``, 11-12 Dec 2026): list, create, change, delete, run on request,
and read each run's answer.

A job runs library skills in order (``/api/fm/skill-files``), then its instruction over their notes, with the tools it
allows, on the model it names, at the times it names (IST, every 15 minutes at most). The worker runs it (job
``fm.task``) as a FurnaceMind conversation of the job's owner; the runs list here, each with its steps and answer.
Every signed-in user reads the jobs and the answers; a supervisor creates jobs and runs them, and changes or deletes
their own (an administrator any). Saves and deletes are audited (``fm.task.save``, ``fm.task.delete``). Follow a run
with the ``job.progress`` / ``job.done`` events of kind ``fm.task``. Times are UTC.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, Request, Response
from pydantic import BaseModel, Field

from api.auth import auth_state, client_address, require_role
from api.errors import ApiError
from api.live import job_store
from api.store import fm_skill_store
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


class RunSkill(BaseModel):
    slug: str
    version: int | None = Field(None, description="Version the run used; null: none could be resolved")
    name: str


class TaskRunDetail(BaseModel):
    run: svc.TaskRunView
    task_name: str
    revision: int | None = Field(None, description="The job's revision the run ran")
    instruction: str = Field("", description="The instruction as the run asked it")
    skills: list[RunSkill] = Field(default_factory=list, description="The skills the run ran, in order")
    tools: list[str] = Field(default_factory=list, description="Tools the run was offered")
    reasoning_level: str | None = Field(None, description="Model profile of the run")
    model: str | None = Field(None, description="Model id of the profile when the run started")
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


@router.get("/options", response_model=svc.TaskOptions, summary="Tools, models, schedules and templates of the form")
def options(store: Annotated[TwinStore, Depends(fm_skill_store)]) -> svc.TaskOptions:
    """The tools a job may allow (grouped; which a plant skill's turn may use), the library skills with a published
    version, the models (reasoning profiles, the recommended one marked), the intervals, schedule presets and job
    templates."""
    return svc.options(store)


@router.get("", response_model=list[svc.TaskView], summary="Scheduled FurnaceMind jobs")
def list_tasks(store: Annotated[TwinStore, Depends(fm_skill_store)]) -> list[svc.TaskView]:
    """Every job, by name, with its skills, its schedule in words, its next slot and its newest run."""
    return svc.list_tasks(store)


@router.post("", response_model=svc.TaskView, status_code=201, summary="Create a job", dependencies=SUPERVISOR)
def create_task(
    body: svc.TaskSave, request: Request, store: Annotated[TwinStore, Depends(fm_skill_store)]
) -> svc.TaskView:
    """Each skill must be in the library with a published version (or the pinned one): 422 otherwise."""
    try:
        return svc.save_task(store, _actor(request), body, owner_id=_principal(request).user_id)
    except svc.TaskError as exc:
        raise ApiError(422, str(exc)) from exc


@router.get("/runs/{run_id}", response_model=TaskRunDetail, summary="A run and its answer")
def get_run(
    run_id: Annotated[int, Path(ge=1, description="Run id")],
    request: Request,
    store: Annotated[TwinStore, Depends(fm_skill_store)],
) -> TaskRunDetail:
    """The run with its steps, the job as it ran, and the FurnaceMind conversation with the answer (charts, dataset
    previews)."""
    try:
        run, conversation = svc.run_detail(store, run_id)
    except NotFound as exc:
        raise ApiError(404, "No run with this id.") from exc
    task = store.fm_tasks.get(run.task_id)
    ran = dict((store.fm_tasks.run(run_id).meta or {}).get("task") or {})  # type: ignore[union-attr]
    skills = list(ran.get("skills") or ([{"slug": ran["skill"], "name": ran["skill"]}] if ran.get("skill") else []))
    return TaskRunDetail(
        run=run,
        task_name=str(ran.get("name") or (task.name if task else "")),
        revision=ran.get("revision"),
        instruction=str(ran.get("instruction") or ""),
        skills=[RunSkill.model_validate(s) for s in skills],
        tools=list(ran.get("tools") or []),
        reasoning_level=ran.get("reasoning_level"),
        model=ran.get("model"),
        conversation=conversation,
        can_continue=conversation is not None and conversation.owner == _principal(request).username,
    )


@router.get("/{task_id}", response_model=svc.TaskView, summary="A task")
def get_task(task_id: TaskId, store: Annotated[TwinStore, Depends(fm_skill_store)]) -> svc.TaskView:
    try:
        return svc.get_task(store, task_id)
    except NotFound as exc:
        raise ApiError(404, "No FurnaceMind task with this id.") from exc


@router.put("/{task_id}", response_model=svc.TaskView, summary="Change a task", dependencies=SUPERVISOR)
def update_task(
    task_id: TaskId, body: svc.TaskSave, request: Request, store: Annotated[TwinStore, Depends(fm_skill_store)]
) -> svc.TaskView:
    """The owner or an administrator; the next slot is computed again from now."""
    try:
        return svc.save_task(store, _actor(request), body, task_id=task_id)
    except NotFound as exc:
        raise ApiError(404, "No FurnaceMind task with this id that you may change.") from exc
    except svc.TaskError as exc:
        raise ApiError(422, str(exc)) from exc


@router.delete("/{task_id}", status_code=204, summary="Delete a task", dependencies=SUPERVISOR)
def delete_task(task_id: TaskId, request: Request, store: Annotated[TwinStore, Depends(fm_skill_store)]) -> Response:
    """The owner or an administrator. The runs go with the task; their conversations stay with their owner."""
    try:
        svc.delete_task(store, _actor(request), task_id)
    except NotFound as exc:
        raise ApiError(404, "No FurnaceMind task with this id that you may change.") from exc
    return Response(status_code=204)


@router.get("/{task_id}/runs", response_model=list[svc.TaskRunView], summary="Runs of a task")
def list_runs(
    task_id: TaskId,
    store: Annotated[TwinStore, Depends(fm_skill_store)],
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
    store: Annotated[TwinStore, Depends(fm_skill_store)],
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
