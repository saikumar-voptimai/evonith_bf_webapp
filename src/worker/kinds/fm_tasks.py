"""Scheduled FurnaceMind jobs in the worker (``services.fm_tasks``, 11-12 Dec 2026; the code keeps *task*).

fm.task       one run: the job's library skills in order, then its instruction, as FurnaceMind turns of its owner
              (``fm_tasks.execute_run`` = the run graph of ``agents.furnacemind.job_graph``), in a thread (the model
              calls and the tools' data fetches block); progress per step ("Step 1 of 2: Shift Pulse", "Composing
              the answer")
dispatch_loop every 30 s (on 30 s boundaries) the due slots of the enabled jobs are taken (``fm_tasks.dispatch``)
              and their runs submitted as ``fm.task`` jobs by ``scheduler`` with the slot as ``scheduled_for``

The dispatcher runs in every worker that has a twin store with the job tables (``fm_skills.ready``: a store not yet at
``twin_0011`` is asked again each minute) unless ``BF_WORKER_FM_TASKS=0`` (the test suite); two workers cannot take one
slot (``FmTaskRepository.claim``). A run the job cannot start (no twin store) or that stops at the time limit ends as
failed.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any

from services import fm_skills, fm_tasks
from services.jobs import FmTaskParams, JobStore
from services.store import twin_store
from worker.runtime import JobContext, handles

log = logging.getLogger("worker")

DISPATCH_S = 30.0


def dispatch_enabled() -> bool:
    """Whether this worker takes the tasks' slots (``BF_WORKER_FM_TASKS``, default on; the test suite turns it off)."""
    return os.environ.get("BF_WORKER_FM_TASKS", "1").strip().lower() not in ("0", "false", "no", "off")


@handles("fm.task")
async def run_task(job: JobContext, params: FmTaskParams) -> dict[str, Any]:
    store = await asyncio.to_thread(twin_store, "twin-worker")
    if store is None:
        raise RuntimeError("no twin store: a FurnaceMind task needs BF_TWIN_DB_URL or DATABASE_URL")
    await asyncio.to_thread(store.fm_tasks.update_run, params.run_id, job_id=job.job_id)
    await job.progress(0.05, "Starting FurnaceMind", force=True)
    loop = asyncio.get_running_loop()

    def progress(fraction: float, message: str) -> None:  # called from the turn's thread
        asyncio.run_coroutine_threadsafe(job.progress(fraction, message, force=True), loop)

    try:
        view = await asyncio.to_thread(fm_tasks.execute_run, store, params.run_id, progress=progress)
    except (asyncio.CancelledError, TimeoutError):
        reason = "Stopped: cancelled or at the time limit of the job."
        await asyncio.to_thread(store.fm_tasks.update_run, params.run_id, status="failed", error=reason)
        raise
    result = view.model_dump(mode="json")
    if view.status == "failed":
        raise RuntimeError(view.error or "the task's turn failed")
    return result


async def _submit(jobs: JobStore, store: Any, run: Any) -> None:
    try:
        record, _duplicate = await jobs.submit(
            fm_tasks.JOB_KIND, {"run_id": run.id}, "scheduler", scheduled_for=run.scheduled_for
        )
    except Exception as exc:  # noqa: BLE001 - the run records why it did not start
        await asyncio.to_thread(
            store.fm_tasks.update_run, run.id, status="failed", error=f"The job could not be queued: {exc}"
        )
        return
    await asyncio.to_thread(store.fm_tasks.update_run, run.id, job_id=record.id)


async def dispatch_loop(ctx: dict[str, Any]) -> None:
    """Take the tasks' due slots every 30 s and submit their runs; errors are logged once a minute at most."""
    warned = 0.0
    while True:
        await asyncio.sleep(DISPATCH_S - (time.time() % DISPATCH_S))
        try:
            store = await asyncio.to_thread(twin_store, "twin-worker")
            if store is None or not await asyncio.to_thread(fm_skills.ready, store):
                continue
            runs = await asyncio.to_thread(fm_tasks.dispatch, store)
            for run in runs:
                await _submit(ctx["store"], store, run)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the twin store briefly unavailable: try again at the next beat
            if time.monotonic() - warned > 60:
                log.warning("FurnaceMind task dispatch failed: %s", exc)
                warned = time.monotonic()
