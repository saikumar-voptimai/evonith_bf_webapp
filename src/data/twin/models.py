"""ORM models of the ``twin`` schema in Neon (SV-0.9, #278): the persistent store of the twin-api and the twin-worker.

| Table | Content | Written by |
|---|---|---|
| ``jobs`` | Job records beyond the 7 days kept in Redis | worker (job archive), housekeeping |
| ``snapshot`` | Hourly twin evaluation of the window [t − 8 h, t) | ``twin.evaluate`` (SV-1.1) |
| ``optimiser_run`` | Optimiser runs (Step 1, Step 2, maximum production), inputs and result | optimiser jobs (SV-1.7) |
| ``plan_decision`` | Accept / reject of a run by a supervisor, append-only | API (SV-1.6) |
| ``optimiser_commentary`` | LLM furnace commentary on a run, with the context it was given | ``optimiser.commentary`` |
| ``shift_record`` | Shift handover record frozen at 06:10, 14:10, 22:10, immutable | ``shift.close`` (SV-2.5) |
| ``shift_report`` | Shift report (data, tables, LLM narrative) of a closed or the running shift | ``report.*`` |
| ``alarm_event`` | Alarms raised and cleared (ω drift, model gap, stale source, job failure, lag) | twin and worker |
| ``facts_version`` | Versioned overlay of the fact register with second-admin review | admin space (SV-4.2) |
| ``operator_inputs`` | Optimiser inputs (prices, stock, availability, bounds), SCD-2 versions | page 9, API (SV-3.1) |
| ``audit_log`` | Admin writes (with the values before and after) and plan decisions, append-only | API |
| ``fm_conversation`` | FurnaceMind conversations of the agent service: owner, title, reasoning level | API (SV-5.1) |
| ``fm_message`` | Their messages in order: text and parts (tool calls and results, figures, dataset previews) | API |
| ``fm_feedback`` | The owner's rating (up or down) and comment on an answer, with its audit row | API (SV-5.2) |
| ``whatif_case`` | An administrator's saved what-if case (FORGE, STRATA) and its latest result | API, worker (SV-4.3) |
| ``fm_task`` | A scheduled FurnaceMind job: its skills, instruction, tools allowed, model, schedule (IST) | API |
| ``fm_task_run`` | One run of a job: trigger, status, the steps, the conversation holding its answer | API, worker |
| ``fm_skill`` | A FurnaceMind skill: a quick button of the chat or a skill of the jobs' library (folder) | API |
| ``fm_skill_version`` | Its versions: a draft, the published one (never changed), the superseded ones | API |

Times are ``timestamptz`` in UTC. Columns queried by time range are indexed (``ix_<table>_<column>``). Values that are
plotted or filtered have typed columns with the unit in the name (``k_trace`` kg/tHM); everything else of a result is
kept in a JSON column (``JSONB`` on PostgreSQL, ``JSON`` on SQLite, which the outage buffer of SV-6.5 uses).

The migration in ``alembic/twin/versions`` creates exactly these tables; ``tests/test_twin_store.py`` compares the two.
Rows of ``shift_record``, ``plan_decision`` and ``audit_log`` cannot be updated or deleted: the migration installs a
trigger that refuses it on PostgreSQL. A version of ``operator_inputs`` can only be closed (``valid_upto`` set once).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    event,
    false,
    func,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SCHEMA = "twin"

NAMING = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

#: JSON document: ``JSONB`` on PostgreSQL, ``JSON`` elsewhere.
JSON_DOC = JSON().with_variant(JSONB(), "postgresql")
#: Surrogate key: ``bigint`` identity on PostgreSQL, ``integer`` row id on SQLite.
BIG_ID = BigInteger().with_variant(Integer(), "sqlite")
#: Server default of the JSON columns that are never null.
EMPTY_JSON = text("'{}'")

JOB_STATES = ("queued", "running", "done", "failed", "cancelled")
SNAPSHOT_STATES = ("complete", "partial", "failed")
RUN_STATES = ("ok", "infeasible", "failed")
RUN_TRIGGERS = ("schedule", "user")
OMEGA_MODES = ("strata", "fixed")
DECISIONS = ("accepted", "rejected")
SEVERITIES = ("warning", "critical")
FACTS_STATES = ("pending", "approved", "rejected")
SHIFT_LETTERS = ("A", "B", "C")
REPORT_KINDS = ("closed", "live")
NARRATIVE_STATES = ("ok", "failed", "skipped")
COMMENTARY_STATES = ("ok", "failed")
#: Where a version of the operator inputs was written: the YAML recorded as version 1, page 9, the API.
OPERATOR_INPUT_ORIGINS = ("seed", "streamlit", "api")
FM_ROLES = ("user", "assistant")
FM_MESSAGE_STATES = ("complete", "failed")
#: Rating of a FurnaceMind answer: page 7's thumbs (polarity positive / negative).
FM_RATINGS = ("up", "down")
REASONING_LEVELS = ("Low", "Medium", "High")
#: Model of a what-if case: FORGE (two-zone balance at a calibration point) or a STRATA plan (SV-4.3).
WHATIF_KINDS = ("forge", "strata")
#: Server default of the JSON list columns (message parts).
EMPTY_JSON_LIST = text("'[]'")
#: State of a scheduled FurnaceMind job's run: waiting for the worker, answering, answered, answered with a step
#: that failed, failed, not run.
FM_TASK_RUN_STATES = ("queued", "running", "complete", "partial", "failed", "skipped")
#: Where a FurnaceMind skill is used: a quick button of the chat page (at most 10) or the jobs' library (at most 20).
FM_SKILL_COLLECTIONS = ("quick", "library")
#: State of a skill version: being edited, in use, replaced by a later published version.
FM_SKILL_VERSION_STATES = ("draft", "published", "superseded")
#: Whom a FurnaceMind preference applies to: the person who saved it, or everyone (and the shift reports).
FM_PREFERENCE_SCOPES = ("personal", "plant")
#: Where a preference came from: a feedback note the check found general, or written on the AI control page.
FM_PREFERENCE_SOURCES = ("feedback", "manual")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class TwinBase(DeclarativeBase):
    metadata = MetaData(schema=SCHEMA, naming_convention=NAMING)
    type_annotation_map = {datetime: DateTime(timezone=True), dict[str, Any]: JSON_DOC}


class Job(TwinBase):
    """A job record of ``services.jobs`` (``JobRecord``), mirrored at every change of state."""

    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    kind: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16))
    params: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)
    input_hash: Mapped[str] = mapped_column(String(64))
    submitted_by: Mapped[str] = mapped_column(String(128))
    submitted_at: Mapped[datetime]
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]
    tries: Mapped[int] = mapped_column(default=0, server_default=text("0"))
    message: Mapped[str | None] = mapped_column(Text)
    result: Mapped[dict[str, Any] | None]
    error: Mapped[str | None] = mapped_column(Text)
    archived_at: Mapped[datetime] = mapped_column(server_default=func.now())
    #: The schedule slot a scheduler job serves (its IST cron time, stored in UTC); null for jobs a user started
    #: (twin_0002, SV-1.7): the schedule audit matches slots to jobs on it.
    scheduled_for: Mapped[datetime | None]
    #: Execution time summed over the tries, s (twin_0002): the runtime of a job that waited between tries.
    run_s: Mapped[float | None] = mapped_column(Float)

    __table_args__ = (
        CheckConstraint(_in("status", JOB_STATES), name="status"),
        Index("ix_jobs_submitted_at", "submitted_at"),
        Index("ix_jobs_kind_submitted_at", "kind", "submitted_at"),
        Index("ix_jobs_finished_at", "finished_at"),
        Index("ix_jobs_scheduled_for", "scheduled_for"),
    )


class Snapshot(TwinBase):
    """Twin evaluation of the window [``window_start``, ``window_end``) (8 h), one row per window end."""

    __tablename__ = "snapshot"

    id: Mapped[int] = mapped_column(BIG_ID, Identity(), primary_key=True)
    window_start: Mapped[datetime]
    window_end: Mapped[datetime]
    evaluated_at: Mapped[datetime]
    job_id: Mapped[str | None] = mapped_column(ForeignKey(f"{SCHEMA}.jobs.id", ondelete="SET NULL"))
    status: Mapped[str] = mapped_column(String(16))
    #: Coke rates, kg/tHM: burnt (TRACE), two-zone balance (FORGE), STRATA with its 1σ, charged.
    k_trace: Mapped[float | None] = mapped_column(Float)
    k_forge: Mapped[float | None] = mapped_column(Float)
    k_strata: Mapped[float | None] = mapped_column(Float)
    k_strata_sd: Mapped[float | None] = mapped_column(Float)
    k_charged: Mapped[float | None] = mapped_column(Float)
    #: Shaft efficiency, dimensionless: implied, STRATA for the window's blend with its 1σ, 14-day calibration.
    omega_imp: Mapped[float | None] = mapped_column(Float)
    omega_strata: Mapped[float | None] = mapped_column(Float)
    omega_strata_sd: Mapped[float | None] = mapped_column(Float)
    omega_cal: Mapped[float | None] = mapped_column(Float)
    #: Every other quantity of the evaluation (production, HMT, Si, moisture, transit), with units in the keys.
    quantities: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)
    #: Data flags of the window (stale or missing sources, provisional DPR).
    flags: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)
    #: Model, calibration and fact-register versions used.
    versions: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)

    __table_args__ = (
        UniqueConstraint("window_end"),
        CheckConstraint(_in("status", SNAPSHOT_STATES), name="status"),
        CheckConstraint("window_start < window_end", name="window"),
        Index("ix_snapshot_evaluated_at", "evaluated_at"),
    )


class OptimiserRun(TwinBase):
    """One optimiser run: the case it solved (``inputs``), the plan (``result``) and its headline numbers."""

    __tablename__ = "optimiser_run"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    job_id: Mapped[str | None] = mapped_column(ForeignKey(f"{SCHEMA}.jobs.id", ondelete="SET NULL"))
    trigger: Mapped[str] = mapped_column(String(16))
    requested_by: Mapped[str] = mapped_column(String(128))
    #: ``step1`` (cheapest production level), ``step2`` (fixed production), ``max_production``.
    mode: Mapped[str] = mapped_column(String(32))
    omega_mode: Mapped[str] = mapped_column(String(16))
    started_at: Mapped[datetime]
    finished_at: Mapped[datetime]
    status: Mapped[str] = mapped_column(String(16))
    production_t_d: Mapped[float | None] = mapped_column(Float)
    #: Ore + flux + fuel − slag credit, Rs/tHM; saving against the charged blend of the last 24 h, Rs/tHM.
    cost_rs_thm: Mapped[float | None] = mapped_column(Float)
    saving_rs_thm: Mapped[float | None] = mapped_column(Float)
    coke_kg_thm: Mapped[float | None] = mapped_column(Float)
    coke_sd_kg_thm: Mapped[float | None] = mapped_column(Float)
    fuel_rate_kg_thm: Mapped[float | None] = mapped_column(Float)
    #: Certainty tier of the plan: High, Medium, Low, Investigate.
    certainty: Mapped[str | None] = mapped_column(String(16))
    inputs: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)
    result: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)
    versions: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)

    __table_args__ = (
        CheckConstraint(_in("status", RUN_STATES), name="status"),
        CheckConstraint(_in("trigger", RUN_TRIGGERS), name="trigger"),
        CheckConstraint(_in("omega_mode", OMEGA_MODES), name="omega_mode"),
        CheckConstraint("started_at <= finished_at", name="times"),
        Index("ix_optimiser_run_started_at", "started_at"),
        Index("ix_optimiser_run_mode_started_at", "mode", "started_at"),
    )


class PlanDecision(TwinBase):
    """A supervisor's decision on a run; a changed decision is a new row, the latest one applies."""

    __tablename__ = "plan_decision"

    id: Mapped[int] = mapped_column(BIG_ID, Identity(), primary_key=True)
    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(f"{SCHEMA}.optimiser_run.id", ondelete="CASCADE"))
    decision: Mapped[str] = mapped_column(String(16))
    decided_by: Mapped[str] = mapped_column(String(128))
    decided_at: Mapped[datetime]
    #: Shift in which the decision was taken, e.g. ``2026-10-27_A``.
    shift_key: Mapped[str | None] = mapped_column(String(16))
    comment: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        CheckConstraint(_in("decision", DECISIONS), name="decision"),
        Index("ix_plan_decision_decided_at", "decided_at"),
        Index("ix_plan_decision_run_id_decided_at", "run_id", "decided_at"),
    )


class OptimiserCommentary(TwinBase):
    """Page 11's furnace commentary on an optimiser run (``optimiser.commentary``): the LLM's text, or why there is
    none (``failed`` after its retry, with the error of each try), and the full context it was given."""

    __tablename__ = "optimiser_commentary"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(f"{SCHEMA}.optimiser_run.id", ondelete="CASCADE"))
    job_id: Mapped[str | None] = mapped_column(ForeignKey(f"{SCHEMA}.jobs.id", ondelete="SET NULL"))
    requested_by: Mapped[str] = mapped_column(String(128))
    generated_at: Mapped[datetime]
    #: ``ok`` or ``failed`` (no text after the retry).
    status: Mapped[str] = mapped_column(String(16))
    #: The commentary (Markdown).
    body: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    tries: Mapped[int] = mapped_column(default=0, server_default=text("0"))
    model: Mapped[str | None] = mapped_column(String(128))
    #: The context as sent (optimiser notes, fact register, the run) and its SHA-1.
    context: Mapped[str] = mapped_column(Text, default="", server_default="")
    context_sha1: Mapped[str] = mapped_column(String(40))
    #: SHA-1 of ``assets/burden_engine/optimiser_notes.md`` as sent, and the fact register version.
    notes_sha1: Mapped[str | None] = mapped_column(String(40))
    facts_version: Mapped[str | None] = mapped_column(String(16))
    #: What the context lacked (the model check, today's charged blend, the live yard, ...).
    missing: Mapped[list[str]] = mapped_column(JSON_DOC, default=list, server_default=EMPTY_JSON_LIST)

    __table_args__ = (
        CheckConstraint(_in("status", COMMENTARY_STATES), name="status"),
        Index("ix_optimiser_commentary_generated_at", "generated_at"),
        Index("ix_optimiser_commentary_run_id_generated_at", "run_id", "generated_at"),
    )


class ShiftRecord(TwinBase):
    """Handover record of a shift: twin values, the plan and its decision, the report. Written once."""

    __tablename__ = "shift_record"

    #: ``YYYY-MM-DD_A`` (date of the shift start in IST).
    shift_key: Mapped[str] = mapped_column(String(16), primary_key=True)
    letter: Mapped[str] = mapped_column(String(1))
    shift_start: Mapped[datetime]
    shift_end: Mapped[datetime]
    closed_at: Mapped[datetime]
    #: Shift means: coke rates kg/tHM, implied shaft efficiency.
    k_trace: Mapped[float | None] = mapped_column(Float)
    k_forge: Mapped[float | None] = mapped_column(Float)
    k_strata: Mapped[float | None] = mapped_column(Float)
    k_charged: Mapped[float | None] = mapped_column(Float)
    omega_imp: Mapped[float | None] = mapped_column(Float)
    #: Frozen twin values of the shift (hourly snapshots, aggregates, flags).
    twin: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)
    plan_run_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey(f"{SCHEMA}.optimiser_run.id"))
    plan_decision: Mapped[str | None] = mapped_column(String(16))
    #: Identifier or link of the shift report.
    report_ref: Mapped[str | None] = mapped_column(String(256))

    __table_args__ = (
        CheckConstraint(_in("letter", SHIFT_LETTERS), name="letter"),
        CheckConstraint(f"plan_decision IS NULL OR {_in('plan_decision', DECISIONS)}", name="plan_decision"),
        CheckConstraint("shift_start < shift_end", name="times"),
        Index("ix_shift_record_shift_start", "shift_start"),
    )


class ShiftReport(TwinBase):
    """A shift report of the FurnaceMind Reports tab (``reports.furnace_report``): the closed shift's, written by
    ``report.shift`` after the shift ends, or the running shift's on demand (``report.live``). The narrative is the
    LLM's analysis; a report whose narrative failed is kept without it (``narrative_status`` failed)."""

    __tablename__ = "shift_report"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    #: ``YYYY-MM-DD_A`` (date of the shift start in IST).
    shift_key: Mapped[str] = mapped_column(String(16))
    letter: Mapped[str] = mapped_column(String(1))
    shift_start: Mapped[datetime]
    shift_end: Mapped[datetime]
    #: ``closed`` (the shift had ended) or ``live`` (the running shift, data up to the request).
    kind: Mapped[str] = mapped_column(String(16))
    trigger: Mapped[str] = mapped_column(String(16))
    requested_by: Mapped[str] = mapped_column(String(128))
    job_id: Mapped[str | None] = mapped_column(ForeignKey(f"{SCHEMA}.jobs.id", ondelete="SET NULL"))
    generated_at: Mapped[datetime]
    #: Rule-based status of the report: STABLE, ATTENTION REQUIRED, UNSTABLE.
    furnace_status: Mapped[str] = mapped_column(String(24))
    #: Shift means: production t/h, fuel, coke and PCI rates kg/tHM, ETA CO %, hot-metal Si %.
    production_rate_t_h: Mapped[float | None] = mapped_column(Float)
    fuel_rate_kg_thm: Mapped[float | None] = mapped_column(Float)
    coke_rate_kg_thm: Mapped[float | None] = mapped_column(Float)
    pci_rate_kg_thm: Mapped[float | None] = mapped_column(Float)
    etaco_pct: Mapped[float | None] = mapped_column(Float)
    hm_si_pct: Mapped[float | None] = mapped_column(Float)
    #: ``ok``, ``failed`` (stored without narrative after the retry) or ``skipped`` (not requested).
    narrative_status: Mapped[str] = mapped_column(String(16))
    narrative: Mapped[str | None] = mapped_column(Text)
    narrative_error: Mapped[str | None] = mapped_column(Text)
    narrative_tries: Mapped[int] = mapped_column(default=0, server_default=text("0"))
    narrative_model: Mapped[str | None] = mapped_column(String(128))
    #: The report's metrics (``ShiftReportData``) and its tables as the Reports tab shows them (``ReportDocument``).
    data: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)
    document: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)

    __table_args__ = (
        CheckConstraint(_in("letter", SHIFT_LETTERS), name="letter"),
        CheckConstraint(_in("kind", REPORT_KINDS), name="kind"),
        CheckConstraint(_in("trigger", RUN_TRIGGERS), name="trigger"),
        CheckConstraint(_in("narrative_status", NARRATIVE_STATES), name="narrative_status"),
        CheckConstraint("shift_start < shift_end", name="times"),
        Index("ix_shift_report_shift_start", "shift_start"),
        Index("ix_shift_report_generated_at", "generated_at"),
        Index("ix_shift_report_shift_key_generated_at", "shift_key", "generated_at"),
    )


class AlarmEvent(TwinBase):
    """An alarm from raise to clear. At most one open alarm per kind and subject."""

    __tablename__ = "alarm_event"

    id: Mapped[int] = mapped_column(BIG_ID, Identity(), primary_key=True)
    #: ``omega_drift``, ``strata_trace_gap``, ``source_stale``, ``job_failed``, ``implied_lag``, ...
    kind: Mapped[str] = mapped_column(String(64))
    #: What the alarm is about (a data source, a job kind); empty when the kind needs no subject.
    subject: Mapped[str] = mapped_column(String(128), default="", server_default="")
    severity: Mapped[str] = mapped_column(String(16))
    message: Mapped[str] = mapped_column(Text)
    details: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)
    raised_at: Mapped[datetime]
    cleared_at: Mapped[datetime | None]
    acknowledged_by: Mapped[str | None] = mapped_column(String(128))
    acknowledged_at: Mapped[datetime | None]

    __table_args__ = (
        CheckConstraint(_in("severity", SEVERITIES), name="severity"),
        CheckConstraint("cleared_at IS NULL OR cleared_at >= raised_at", name="cleared_after_raised"),
        Index("ix_alarm_event_raised_at", "raised_at"),
        Index(
            "uq_alarm_event_open",
            "kind",
            "subject",
            unique=True,
            postgresql_where=text("cleared_at IS NULL"),
            sqlite_where=text("cleared_at IS NULL"),
        ),
    )


class FactsVersion(TwinBase):
    """A version of the fact-register overlay: the facts it changes against the register file ``base_version``."""

    __tablename__ = "facts_version"

    id: Mapped[int] = mapped_column(BIG_ID, Identity(), primary_key=True)
    version: Mapped[int] = mapped_column(Integer)
    #: Version of ``config/facts_register.json`` the overlay applies to, e.g. ``1.8``.
    base_version: Mapped[str] = mapped_column(String(16))
    parent_version: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16))
    #: Changed facts by id: ``{"ASM-08": {"value": 185, "band": [170, 200]}}``.
    overlay: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)
    content_hash: Mapped[str] = mapped_column(String(64))
    #: The overlay changes the status of a fact: a second administrator must review it.
    second_review: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    note: Mapped[str | None] = mapped_column(Text)
    created_by: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime]
    reviewed_by: Mapped[str | None] = mapped_column(String(128))
    reviewed_at: Mapped[datetime | None]

    __table_args__ = (
        UniqueConstraint("version"),
        CheckConstraint(_in("status", FACTS_STATES), name="status"),
        CheckConstraint(
            "NOT second_review OR reviewed_by IS NULL OR reviewed_by <> created_by", name="second_reviewer"
        ),
        CheckConstraint("(status = 'pending') = (reviewed_at IS NULL)", name="reviewed_when_decided"),
        Index("ix_facts_version_created_at", "created_at"),
    )


class OperatorInputs(TwinBase):
    """A version of the operator inputs of the Blend Mix Optimiser and the Burden & Fuel Optimiser, valid in
    [``valid_from``, ``valid_upto``) (SCD-2; the current version has no ``valid_upto``).

    ``inputs`` is the document of ``src/config/bmo_operator_inputs.yml``: ferrous selection, prices and share bounds;
    flux prices, stock and quantity bounds; slag targets and charging limits; fuel prices and ash chemistry; held
    hot-metal chemistry; dust inputs (units in the keys). A save closes the current version and opens the next one in
    the same transaction as its ``audit_log`` row; on PostgreSQL a trigger refuses any other change and every delete.
    """

    __tablename__ = "operator_inputs"

    id: Mapped[int] = mapped_column(BIG_ID, Identity(), primary_key=True)
    version: Mapped[int] = mapped_column(Integer)
    valid_from: Mapped[datetime]
    #: End of the validity; null for the current version.
    valid_upto: Mapped[datetime | None]
    author: Mapped[str] = mapped_column(String(128))
    #: ``seed`` (the YAML recorded as version 1), ``streamlit`` (page 9) or ``api``.
    origin: Mapped[str] = mapped_column(String(16))
    note: Mapped[str | None] = mapped_column(Text)
    inputs: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)
    #: SHA-256 of ``inputs`` in canonical JSON: a save that changes nothing writes no version.
    content_hash: Mapped[str] = mapped_column(String(64))

    __table_args__ = (
        UniqueConstraint("version"),
        CheckConstraint(_in("origin", OPERATOR_INPUT_ORIGINS), name="origin"),
        CheckConstraint("valid_upto IS NULL OR valid_upto > valid_from", name="validity"),
        Index("ix_operator_inputs_valid_from", "valid_from"),
        # At most one current version.
        Index(
            "uq_operator_inputs_current",
            text("(valid_upto IS NULL)"),
            unique=True,
            postgresql_where=text("valid_upto IS NULL"),
            sqlite_where=text("valid_upto IS NULL"),
        ),
    )


class AuditLog(TwinBase):
    """One admin write or plan decision: who, what, on which object, when, with the details of the change.

    An admin write (``services.audit.admin_write``, SV-4.1) also records the object's fields before and after the
    write, in the transaction of the write (twin_0003): ``before`` is null for a created object, ``after`` for a
    deleted one, and both are null on entries that record only ``details`` (plan decisions, fact-register reviews).
    """

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(BIG_ID, Identity(), primary_key=True)
    at: Mapped[datetime] = mapped_column(server_default=func.now())
    actor: Mapped[str] = mapped_column(String(128))
    role: Mapped[str | None] = mapped_column(String(16))
    #: ``plan.decide``, ``facts.propose``, ``facts.review``, ``alarm.acknowledge``, ``job.cancel``, ...
    action: Mapped[str] = mapped_column(String(64))
    object_type: Mapped[str] = mapped_column(String(64))
    object_id: Mapped[str | None] = mapped_column(String(128))
    details: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)
    client_ip: Mapped[str | None] = mapped_column(String(64))
    #: The written object's fields before and after an admin write (JSON objects, units in the keys where they apply).
    before: Mapped[dict[str, Any] | None]
    after: Mapped[dict[str, Any] | None]

    __table_args__ = (
        Index("ix_audit_log_at", "at"),
        Index("ix_audit_log_actor_at", "actor", "at"),
        Index("ix_audit_log_object_type_object_id_at", "object_type", "object_id", "at"),
    )


class FmConversation(TwinBase):
    """A FurnaceMind conversation of the agent service (``services.furnacemind``, SV-5.1).

    Owned by the twin-api user who created it; ``message_count`` is the ``seq`` of its last message.
    """

    __tablename__ = "fm_conversation"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    #: Username of the twin-api session; ``owner_id`` the ``identity.users`` id when the session carries it.
    owner: Mapped[str] = mapped_column(String(128))
    owner_id: Mapped[str | None] = mapped_column(String(64))
    #: First user message, shortened (empty until the first message).
    title: Mapped[str] = mapped_column(String(200), default="", server_default="")
    #: OpenRouter reasoning profile of the conversation: Low, Medium, High.
    reasoning_level: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]
    message_count: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    meta: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)

    __table_args__ = (
        CheckConstraint(_in("reasoning_level", REASONING_LEVELS), name="reasoning_level"),
        CheckConstraint("message_count >= 0", name="message_count"),
        Index("ix_fm_conversation_updated_at", "updated_at"),
        Index("ix_fm_conversation_owner_updated_at", "owner", "updated_at"),
    )


class FmMessage(TwinBase):
    """One message of a FurnaceMind conversation: user question or assistant answer, numbered ``seq`` 1, 2, ...

    ``content`` is the text replayed to the model; ``parts`` what the answer showed, in order: ``tool_call``,
    ``tool_result``, ``plotly`` (figure JSON), ``dataset`` (preview of the first rows) and ``text``.
    """

    __tablename__ = "fm_message"

    id: Mapped[int] = mapped_column(BIG_ID, Identity(), primary_key=True)
    conversation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(f"{SCHEMA}.fm_conversation.id", ondelete="CASCADE"))
    seq: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text, default="", server_default="")
    parts: Mapped[list[dict[str, Any]]] = mapped_column(JSON_DOC, default=list, server_default=EMPTY_JSON_LIST)
    #: ``complete``, or ``failed`` when the model was unavailable (``content`` is then the operator message).
    status: Mapped[str] = mapped_column(String(16), default="complete", server_default="complete")
    #: Model that answered (assistant messages).
    model: Mapped[str | None] = mapped_column(String(128))
    #: Owner id of the turn's artifacts (assistant messages).
    turn_id: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime]
    #: Reasoning level, model status and error, durations (s) of the turn.
    meta: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)

    __table_args__ = (
        UniqueConstraint("conversation_id", "seq"),
        CheckConstraint(_in("role", FM_ROLES), name="role"),
        CheckConstraint(_in("status", FM_MESSAGE_STATES), name="status"),
        CheckConstraint("seq >= 1", name="seq"),
        Index("ix_fm_message_created_at", "created_at"),
    )


class FmFeedback(TwinBase):
    """The conversation owner's feedback on one FurnaceMind answer (SV-5.2): rating ``up`` or ``down`` (page 7's
    thumbs) and a comment. One row per answer, changed in place by a later save; every save writes its audit row
    (``fm.feedback``, the values before and after) in the same transaction. Deleting the conversation deletes it.
    """

    __tablename__ = "fm_feedback"

    id: Mapped[int] = mapped_column(BIG_ID, Identity(), primary_key=True)
    conversation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(f"{SCHEMA}.fm_conversation.id", ondelete="CASCADE"))
    #: ``seq`` of the rated assistant message.
    seq: Mapped[int] = mapped_column(Integer)
    author: Mapped[str] = mapped_column(String(128))
    author_id: Mapped[str | None] = mapped_column(String(64))
    rating: Mapped[str] = mapped_column(String(8))
    comment: Mapped[str] = mapped_column(Text, default="", server_default="")
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]
    #: The AI check of a thumbs-down note (twin_0012, ``services.fm_preferences``): ``decision`` (conversation: about
    #: that answer only; preference: general, saved as ``preference_id``; skipped, failed), ``reason``, ``at``, the
    #: ``updated_at`` of the feedback it checked. Null until checked; a later save of the feedback clears it. Deferred:
    #: read only from a store that has it (``FurnaceMindRepository.has_review``), so a store a release has not yet
    #: migrated still shows its conversations.
    review: Mapped[dict[str, Any] | None] = mapped_column(JSON_DOC, deferred=True)

    __table_args__ = (
        UniqueConstraint("conversation_id", "seq"),
        CheckConstraint(_in("rating", FM_RATINGS), name="rating"),
        CheckConstraint("seq >= 1", name="seq"),
        Index("ix_fm_feedback_updated_at", "updated_at"),
    )


class FmPreference(TwinBase):
    """How a person, or the whole plant, wants FurnaceMind's answers (user decisions 16 Dec 2026), sent with every AI
    answer (``services.fm_preferences.prompt_block``): a ``personal`` one of ``owner`` (from a thumbs-down note the
    check found general, or written on the AI control page), or a ``plant`` one (no owner; supervisors and
    administrators write it, or make a personal one plant-wide). Turned off with ``active``; changes write their
    audit row (``fm.preference.*``) in the same transaction."""

    __tablename__ = "fm_preference"

    id: Mapped[int] = mapped_column(BIG_ID, Identity(), primary_key=True)
    scope: Mapped[str] = mapped_column(String(16))
    owner: Mapped[str | None] = mapped_column(String(128))
    owner_id: Mapped[str | None] = mapped_column(String(64))
    text: Mapped[str] = mapped_column(String(300))
    active: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    source: Mapped[str] = mapped_column(String(16), default="manual", server_default="manual")
    #: The feedback it came from (null when written by hand, or the feedback's conversation was deleted).
    feedback_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey(f"{SCHEMA}.fm_feedback.id", ondelete="SET NULL")
    )
    #: Where it came from in words ("from your feedback on 16 Dec 2026, answer about ...").
    source_note: Mapped[str] = mapped_column(String(300), default="", server_default="")
    created_by: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime]
    updated_by: Mapped[str] = mapped_column(String(128))
    updated_at: Mapped[datetime]

    __table_args__ = (
        CheckConstraint(_in("scope", FM_PREFERENCE_SCOPES), name="scope"),
        CheckConstraint(_in("source", FM_PREFERENCE_SOURCES), name="source"),
        CheckConstraint(
            "(scope = 'plant' AND owner IS NULL) OR (scope = 'personal' AND owner IS NOT NULL)", name="owner"
        ),
        Index("ix_fm_preference_scope_owner", "scope", "owner"),
        Index("ix_fm_preference_updated_at", "updated_at"),
    )


class WhatIfCase(TwinBase):
    """A what-if case saved by an administrator (SV-4.3): FORGE levers or a STRATA plan (forced blend, controls), and
    the result of its latest run (``whatif.forge`` / ``whatif.strata``, with the calibration, the what-if day and the
    fact-register version it used). Saves and deletes write their audit row (``whatif.save``, ``whatif.delete``) in the
    same transaction; the worker's result is not an admin write.
    """

    __tablename__ = "whatif_case"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    #: Username of the administrator who saved it; only that user lists, changes, runs or deletes it.
    owner: Mapped[str] = mapped_column(String(128))
    kind: Mapped[str] = mapped_column(String(16))
    name: Mapped[str] = mapped_column(String(80))
    #: The case: FORGE ``{"levers": {...}}``; STRATA ``{"blend": {...} | null, "settings": {...} | null}``.
    inputs: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]
    #: Latest result of the case, null before its first run.
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON_DOC)
    result_job_id: Mapped[str | None] = mapped_column(String(64))
    result_at: Mapped[datetime | None]
    #: Fact-register version the latest result used (``FactRegister.label``, e.g. ``1.8 + overlay 2``).
    facts_version: Mapped[str | None] = mapped_column(String(32))

    __table_args__ = (
        CheckConstraint(_in("kind", WHATIF_KINDS), name="kind"),
        Index("ix_whatif_case_updated_at", "updated_at"),
        Index("ix_whatif_case_owner_kind", "owner", "kind"),
    )


class FmTask(TwinBase):
    """A scheduled FurnaceMind job (``services.fm_tasks``, 11-12 Dec 2026): the library skills it runs in order (each
    a step of its own), the instruction that composes their notes (or the question alone), the tools it may use, the
    model (``reasoning_level``: the configured profile) and when it runs (``schedule``, IST). ``next_run_at`` is the
    next slot the worker's dispatcher takes (null: run by hand only, or disabled). Saves and deletes write their audit
    row (``fm.task.save``, ``fm.task.delete``) in the same transaction.
    """

    __tablename__ = "fm_task"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    #: Username who saved it; its runs' conversations are theirs (they can ask a follow-up).
    owner: Mapped[str] = mapped_column(String(128))
    owner_id: Mapped[str | None] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(80))
    instruction: Mapped[str] = mapped_column(Text, default="", server_default="")
    #: Library skills run first, in order: ``[{"slug": "shift_pulse", "version": null}]`` (null: the latest
    #: published version; a number pins that version).
    skills: Mapped[list[dict[str, Any]]] = mapped_column(JSON_DOC, default=list, server_default=EMPTY_JSON_LIST)
    #: Names of the agent's tools the task may use.
    tools: Mapped[list[str]] = mapped_column(JSON_DOC, default=list, server_default=EMPTY_JSON_LIST)
    #: ``{"kind": "times", "times": ["06:15"], "days": [0, ..., 6]}``, ``{"kind": "interval", "every_hours": 4,
    #: "minute": 15}`` or ``{"kind": "manual"}`` (``services.fm_tasks.TaskSchedule``).
    schedule: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)
    reasoning_level: Mapped[str] = mapped_column(String(16))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    #: Counts the saves (1 on creation); each run records the revision it ran.
    revision: Mapped[int] = mapped_column(Integer, default=1, server_default=text("1"))
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]
    next_run_at: Mapped[datetime | None]
    last_run_at: Mapped[datetime | None]

    __table_args__ = (
        CheckConstraint(_in("reasoning_level", REASONING_LEVELS), name="reasoning_level"),
        Index("ix_fm_task_updated_at", "updated_at"),
        Index("ix_fm_task_next_run_at", "next_run_at"),
    )


class FmTaskRun(TwinBase):
    """One run of a scheduled FurnaceMind task: by the schedule (``scheduled_for`` its slot) or by a user. The
    answer is a FurnaceMind conversation of the task's owner (``conversation_id``); ``summary`` its first lines.
    ``meta`` keeps the task as it ran (name, instruction, skill, tools) and the turn's figures (duration, tool calls,
    model)."""

    __tablename__ = "fm_task_run"

    id: Mapped[int] = mapped_column(BIG_ID, Identity(), primary_key=True)
    task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(f"{SCHEMA}.fm_task.id", ondelete="CASCADE"))
    trigger: Mapped[str] = mapped_column(String(16))
    requested_by: Mapped[str] = mapped_column(String(128))
    scheduled_for: Mapped[datetime | None]
    created_at: Mapped[datetime]
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]
    status: Mapped[str] = mapped_column(String(16))
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(f"{SCHEMA}.fm_conversation.id", ondelete="SET NULL")
    )
    job_id: Mapped[str | None] = mapped_column(String(64))
    summary: Mapped[str] = mapped_column(Text, default="", server_default="")
    error: Mapped[str | None] = mapped_column(Text)
    meta: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)

    __table_args__ = (
        CheckConstraint(_in("trigger", RUN_TRIGGERS), name="trigger"),
        CheckConstraint(_in("status", FM_TASK_RUN_STATES), name="status"),
        Index("ix_fm_task_run_created_at", "created_at"),
        Index("ix_fm_task_run_task_id_created_at", "task_id", "created_at"),
    )


class FmSkill(TwinBase):
    """A FurnaceMind skill (``services.fm_skills``, 12 Dec 2026): a quick button of the chat page (``collection``
    quick, ``position`` its order) or a skill of the scheduled jobs' library (``folder``). Its text lives in its
    versions (``FmSkillVersion``). ``slug`` names it for good (jobs and files name skills by it); one skill per slug
    and collection is live (not archived). Changes write their audit row (``fm.skill.*``) in the same transaction.
    """

    __tablename__ = "fm_skill"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    collection: Mapped[str] = mapped_column(String(16))
    slug: Mapped[str] = mapped_column(String(64))
    #: Library folder (one level), empty for a quick button.
    folder: Mapped[str] = mapped_column(String(40), default="", server_default="")
    #: Order of the quick buttons (ascending); 0 in the library.
    position: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    #: Counts every change (draft saved, published, moved, archived): an edit states the revision it started from.
    revision: Mapped[int] = mapped_column(Integer, default=1, server_default=text("1"))
    created_by: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]
    #: Set when the skill is taken out of use; its slug is then free again.
    archived_at: Mapped[datetime | None]

    __table_args__ = (
        CheckConstraint(_in("collection", FM_SKILL_COLLECTIONS), name="collection"),
        Index("ix_fm_skill_updated_at", "updated_at"),
        Index(
            "uq_fm_skill_live_slug",
            "collection",
            "slug",
            unique=True,
            postgresql_where=text("archived_at IS NULL"),
            sqlite_where=text("archived_at IS NULL"),
        ),
    )


class FmSkillVersion(TwinBase):
    """A version of a FurnaceMind skill: the header (name, description, button text, the plant analysis that computes
    its numbers, the tools) and the body (Markdown: the instructions, for an analysis the note's layout). A skill has
    at most one draft (edited in place) and one published version (the one in use); publishing supersedes the
    previous one. On PostgreSQL a trigger refuses any change to a published or superseded version other than its
    supersession, and the delete of any but a draft."""

    __tablename__ = "fm_skill_version"

    id: Mapped[int] = mapped_column(BIG_ID, Identity(), primary_key=True)
    skill_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(f"{SCHEMA}.fm_skill.id", ondelete="CASCADE"))
    version: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16))
    name: Mapped[str] = mapped_column(String(60))
    description: Mapped[str] = mapped_column(String(300), default="", server_default="")
    #: Text the chat shows for a click (``{shift_date}`` and other variables filled in); empty: the name.
    button_text: Mapped[str] = mapped_column(String(120), default="", server_default="")
    #: Key of the plant analysis (``agents.furnacemind.plant_skills.SKILLS``) that computes the numbers; null: the
    #: body is the question.
    analysis: Mapped[str | None] = mapped_column(String(32))
    #: Names of the agent's tools the skill may use.
    tools: Mapped[list[str]] = mapped_column(JSON_DOC, default=list, server_default=EMPTY_JSON_LIST)
    body: Mapped[str] = mapped_column(Text, default="", server_default="")
    #: SHA-256 of the header and body: a save that changes nothing writes nothing.
    content_hash: Mapped[str] = mapped_column(String(64))
    change_note: Mapped[str] = mapped_column(String(300), default="", server_default="")
    created_by: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime]
    published_by: Mapped[str | None] = mapped_column(String(128))
    published_at: Mapped[datetime | None]

    __table_args__ = (
        UniqueConstraint("skill_id", "version"),
        CheckConstraint(_in("status", FM_SKILL_VERSION_STATES), name="status"),
        Index("ix_fm_skill_version_created_at", "created_at"),
        Index(
            "uq_fm_skill_version_draft",
            "skill_id",
            unique=True,
            postgresql_where=text("status = 'draft'"),
            sqlite_where=text("status = 'draft'"),
        ),
        Index(
            "uq_fm_skill_version_published",
            "skill_id",
            unique=True,
            postgresql_where=text("status = 'published'"),
            sqlite_where=text("status = 'published'"),
        ),
    )


#: Tables whose rows are written once; the migration's trigger refuses UPDATE and DELETE on PostgreSQL.
APPEND_ONLY = ("shift_record", "plan_decision", "audit_log")

#: Time columns queried by range, each the leading column of an index.
TIME_INDEXED = {
    "jobs": ("submitted_at", "finished_at", "scheduled_for"),
    "snapshot": ("window_end", "evaluated_at"),
    "optimiser_run": ("started_at",),
    "optimiser_commentary": ("generated_at",),
    "plan_decision": ("decided_at",),
    "shift_record": ("shift_start",),
    "shift_report": ("shift_start", "generated_at"),
    "alarm_event": ("raised_at",),
    "facts_version": ("created_at",),
    "operator_inputs": ("valid_from",),
    "audit_log": ("at",),
    "fm_conversation": ("updated_at",),
    "fm_message": ("created_at",),
    "fm_feedback": ("updated_at",),
    "whatif_case": ("updated_at",),
    "fm_task": ("updated_at",),
    "fm_task_run": ("created_at",),
    "fm_skill": ("updated_at",),
    "fm_skill_version": ("created_at",),
    "fm_preference": ("updated_at",),
}


def _utc_on_sqlite(target: Any, context: Any, *_: Any) -> None:
    """SQLite keeps no time zone: a ``timestamptz`` column comes back naive (the UTC it was written in). Rows loaded
    from a SQLite store (the demo's, the outage buffer's) get UTC attached, so every view serialises them as on
    PostgreSQL (with an offset) and the SPA does not read them as local time. Set through ``__dict__``: nothing is
    marked changed."""
    session = getattr(context, "session", None)
    bind = session.get_bind() if session is not None else None
    if bind is None or bind.dialect.name != "sqlite":
        return
    for prop in target.__mapper__.column_attrs:
        value = target.__dict__.get(prop.key)
        if isinstance(value, datetime) and value.tzinfo is None:
            target.__dict__[prop.key] = value.replace(tzinfo=UTC)


event.listen(TwinBase, "load", _utc_on_sqlite, propagate=True)
event.listen(TwinBase, "refresh", _utc_on_sqlite, propagate=True)
