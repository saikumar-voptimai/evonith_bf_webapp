"""FurnaceMind preferences; the AI check of a feedback note.

Revision ID: twin_0012
Revises: twin_0011
Create Date: 2026-12-16

``fm_preference`` (user decisions 16 Dec 2026): how a person (``personal``, with its ``owner``) or the whole plant
(``plant``, no owner) wants FurnaceMind's answers, sent with every AI answer (``services.fm_preferences``). A personal
one comes from a thumbs-down note the AI check found general (``source`` feedback, ``feedback_id``), or is written on
the AI control page; supervisors and administrators write plant-wide ones or make a personal one plant-wide.
``fm_feedback.review``: what the check decided about the note (the conversation only, or a preference), null until
checked.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "twin_0012"
down_revision = "twin_0011"
branch_labels = None
depends_on = None

S = "twin"
TZ = sa.DateTime(timezone=True)
JSONB = postgresql.JSONB(astext_type=sa.Text())


def upgrade() -> None:
    op.add_column("fm_feedback", sa.Column("review", JSONB, nullable=True), schema=S)
    op.create_table(
        "fm_preference",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("scope", sa.String(16), nullable=False),
        sa.Column("owner", sa.String(128), nullable=True),
        sa.Column("owner_id", sa.String(64), nullable=True),
        sa.Column("text", sa.String(300), nullable=False),
        sa.Column("active", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column("source", sa.String(16), server_default="manual", nullable=False),
        sa.Column("feedback_id", sa.BigInteger(), nullable=True),
        sa.Column("source_note", sa.String(300), server_default="", nullable=False),
        sa.Column("created_by", sa.String(128), nullable=False),
        sa.Column("created_at", TZ, nullable=False),
        sa.Column("updated_by", sa.String(128), nullable=False),
        sa.Column("updated_at", TZ, nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_fm_preference")),
        sa.ForeignKeyConstraint(
            ["feedback_id"],
            [f"{S}.fm_feedback.id"],
            name=op.f("fk_fm_preference_feedback_id_fm_feedback"),
            ondelete="SET NULL",
        ),
        sa.CheckConstraint("scope IN ('personal', 'plant')", name=op.f("ck_fm_preference_scope")),
        sa.CheckConstraint("source IN ('feedback', 'manual')", name=op.f("ck_fm_preference_source")),
        sa.CheckConstraint(
            "(scope = 'plant' AND owner IS NULL) OR (scope = 'personal' AND owner IS NOT NULL)",
            name=op.f("ck_fm_preference_owner"),
        ),
        schema=S,
    )
    op.create_index("ix_fm_preference_scope_owner", "fm_preference", ["scope", "owner"], schema=S)
    op.create_index("ix_fm_preference_updated_at", "fm_preference", ["updated_at"], schema=S)


def downgrade() -> None:
    op.drop_index("ix_fm_preference_updated_at", table_name="fm_preference", schema=S)
    op.drop_index("ix_fm_preference_scope_owner", table_name="fm_preference", schema=S)
    op.drop_table("fm_preference", schema=S)
    op.drop_column("fm_feedback", "review", schema=S)
