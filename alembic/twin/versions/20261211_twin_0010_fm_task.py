"""Scheduled FurnaceMind tasks and their runs.

Revision ID: twin_0010
Revises: twin_0009
Create Date: 2026-12-11

``fm_task``: a FurnaceMind task a user schedules (``services.fm_tasks``): the instruction, a quick skill, the tools the
agent may use, the schedule (IST) and the next slot the worker's dispatcher takes. Saves and deletes write their
``audit_log`` row (``fm.task.save``, ``fm.task.delete``) in the same transaction. ``fm_task_run``: each run (by the
schedule or by a user), its state and the FurnaceMind conversation holding the answer.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "twin_0010"
down_revision = "twin_0009"
branch_labels = None
depends_on = None

S = "twin"
TZ = sa.DateTime(timezone=True)
JSONB = postgresql.JSONB(astext_type=sa.Text())


def upgrade() -> None:
    op.create_table(
        "fm_task",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("owner", sa.String(128), nullable=False),
        sa.Column("owner_id", sa.String(64), nullable=True),
        sa.Column("name", sa.String(80), nullable=False),
        sa.Column("instruction", sa.Text(), server_default="", nullable=False),
        sa.Column("skill", sa.String(64), nullable=True),
        sa.Column("tools", JSONB, server_default=sa.text("'[]'"), nullable=False),
        sa.Column("schedule", JSONB, server_default=sa.text("'{}'"), nullable=False),
        sa.Column("reasoning_level", sa.String(16), nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column("created_at", TZ, nullable=False),
        sa.Column("updated_at", TZ, nullable=False),
        sa.Column("next_run_at", TZ, nullable=True),
        sa.Column("last_run_at", TZ, nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_fm_task")),
        sa.CheckConstraint("reasoning_level IN ('Low', 'Medium', 'High')", name=op.f("ck_fm_task_reasoning_level")),
        schema=S,
    )
    op.create_index(op.f("ix_fm_task_updated_at"), "fm_task", ["updated_at"], schema=S)
    op.create_index(op.f("ix_fm_task_next_run_at"), "fm_task", ["next_run_at"], schema=S)

    op.create_table(
        "fm_task_run",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("task_id", sa.Uuid(), nullable=False),
        sa.Column("trigger", sa.String(16), nullable=False),
        sa.Column("requested_by", sa.String(128), nullable=False),
        sa.Column("scheduled_for", TZ, nullable=True),
        sa.Column("created_at", TZ, nullable=False),
        sa.Column("started_at", TZ, nullable=True),
        sa.Column("finished_at", TZ, nullable=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=True),
        sa.Column("job_id", sa.String(64), nullable=True),
        sa.Column("summary", sa.Text(), server_default="", nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("meta", JSONB, server_default=sa.text("'{}'"), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_fm_task_run")),
        sa.ForeignKeyConstraint(
            ["task_id"], [f"{S}.fm_task.id"], name=op.f("fk_fm_task_run_task_id_fm_task"), ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            [f"{S}.fm_conversation.id"],
            name=op.f("fk_fm_task_run_conversation_id_fm_conversation"),
            ondelete="SET NULL",
        ),
        sa.CheckConstraint("trigger IN ('schedule', 'user')", name=op.f("ck_fm_task_run_trigger")),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'complete', 'failed', 'skipped')", name=op.f("ck_fm_task_run_status")
        ),
        schema=S,
    )
    op.create_index(op.f("ix_fm_task_run_created_at"), "fm_task_run", ["created_at"], schema=S)
    op.create_index(op.f("ix_fm_task_run_task_id_created_at"), "fm_task_run", ["task_id", "created_at"], schema=S)


def downgrade() -> None:
    op.drop_table("fm_task_run", schema=S)
    op.drop_table("fm_task", schema=S)
