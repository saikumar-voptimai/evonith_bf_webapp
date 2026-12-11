"""FurnaceMind skills with versions; scheduled jobs that run several library skills.

Revision ID: twin_0011
Revises: twin_0010
Create Date: 2026-12-12

``fm_skill``: a FurnaceMind skill, a quick button of the chat page (``collection`` quick, at most 10) or a skill of the
scheduled jobs' library (``collection`` library, at most 20, in folders); ``slug`` names it for good, one live skill
per slug and collection. ``fm_skill_version``: its versions (``services.fm_skills``): one draft edited in place, one
published version in use, the superseded ones; a trigger refuses any change to a published or superseded version
other than its supersession, and the delete of any but a draft. Changes write their ``audit_log`` row (``fm.skill.*``)
in the same transaction.

``fm_task`` (a scheduled job) runs library skills in order: ``skill`` (one quick-skill slug) becomes ``skills``
(``[{"slug", "version"}]``, version null = the latest published); ``revision`` counts its saves. ``fm_task_run``
gains the state ``partial`` (a step failed, the others answered).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "twin_0011"
down_revision = "twin_0010"
branch_labels = None
depends_on = None

S = "twin"
TZ = sa.DateTime(timezone=True)
JSONB = postgresql.JSONB(astext_type=sa.Text())
VERSION_FIELDS = (
    "id, skill_id, version, name, description, button_text, analysis, tools, body, content_hash, change_note, "
    "created_by, created_at, published_by, published_at"
)


def _fields(prefix: str) -> str:
    return ", ".join(f"{prefix}.{f.strip()}" for f in VERSION_FIELDS.split(","))


def upgrade() -> None:
    op.create_table(
        "fm_skill",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("collection", sa.String(16), nullable=False),
        sa.Column("slug", sa.String(64), nullable=False),
        sa.Column("folder", sa.String(40), server_default="", nullable=False),
        sa.Column("position", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("revision", sa.Integer(), server_default=sa.text("1"), nullable=False),
        sa.Column("created_by", sa.String(128), nullable=False),
        sa.Column("created_at", TZ, nullable=False),
        sa.Column("updated_at", TZ, nullable=False),
        sa.Column("archived_at", TZ, nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_fm_skill")),
        sa.CheckConstraint("collection IN ('quick', 'library')", name=op.f("ck_fm_skill_collection")),
        schema=S,
    )
    op.create_index(op.f("ix_fm_skill_updated_at"), "fm_skill", ["updated_at"], schema=S)
    op.create_index(
        op.f("uq_fm_skill_live_slug"),
        "fm_skill",
        ["collection", "slug"],
        unique=True,
        schema=S,
        postgresql_where=sa.text("archived_at IS NULL"),
    )

    op.create_table(
        "fm_skill_version",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("skill_id", sa.Uuid(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("name", sa.String(60), nullable=False),
        sa.Column("description", sa.String(300), server_default="", nullable=False),
        sa.Column("button_text", sa.String(120), server_default="", nullable=False),
        sa.Column("analysis", sa.String(32), nullable=True),
        sa.Column("tools", JSONB, server_default=sa.text("'[]'"), nullable=False),
        sa.Column("body", sa.Text(), server_default="", nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("change_note", sa.String(300), server_default="", nullable=False),
        sa.Column("created_by", sa.String(128), nullable=False),
        sa.Column("created_at", TZ, nullable=False),
        sa.Column("published_by", sa.String(128), nullable=True),
        sa.Column("published_at", TZ, nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_fm_skill_version")),
        sa.ForeignKeyConstraint(
            ["skill_id"], [f"{S}.fm_skill.id"], name=op.f("fk_fm_skill_version_skill_id_fm_skill"), ondelete="CASCADE"
        ),
        sa.UniqueConstraint("skill_id", "version", name=op.f("uq_fm_skill_version_skill_id_version")),
        sa.CheckConstraint("status IN ('draft', 'published', 'superseded')", name=op.f("ck_fm_skill_version_status")),
        schema=S,
    )
    op.create_index(op.f("ix_fm_skill_version_created_at"), "fm_skill_version", ["created_at"], schema=S)
    for status in ("draft", "published"):
        op.create_index(
            op.f(f"uq_fm_skill_version_{status}"),
            "fm_skill_version",
            ["skill_id"],
            unique=True,
            schema=S,
            postgresql_where=sa.text(f"status = '{status}'"),
        )
    op.execute(
        f"""
        CREATE FUNCTION {S}.fm_skill_version_frozen() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF OLD.status = 'draft' THEN
                IF TG_OP = 'DELETE' THEN
                    RETURN OLD;
                END IF;
                RETURN NEW;
            END IF;
            IF TG_OP = 'UPDATE' AND OLD.status = 'published' AND NEW.status = 'superseded'
               AND ({_fields("NEW")}) IS NOT DISTINCT FROM ({_fields("OLD")})
            THEN
                RETURN NEW;
            END IF;
            RAISE EXCEPTION '{S}.fm_skill_version: a published version is never changed; % refused', TG_OP
                USING ERRCODE = 'restrict_violation';
        END
        $$
        """
    )
    op.execute(
        f"CREATE TRIGGER fm_skill_version_frozen BEFORE UPDATE OR DELETE ON {S}.fm_skill_version "
        f"FOR EACH ROW EXECUTE FUNCTION {S}.fm_skill_version_frozen()"
    )

    # A scheduled job runs library skills in order: the one quick-skill slug becomes a list.
    op.add_column("fm_task", sa.Column("skills", JSONB, server_default=sa.text("'[]'"), nullable=False), schema=S)
    op.add_column("fm_task", sa.Column("revision", sa.Integer(), server_default=sa.text("1"), nullable=False), schema=S)
    op.execute(
        f"UPDATE {S}.fm_task SET skills = jsonb_build_array(jsonb_build_object('slug', skill, 'version', NULL)) "
        "WHERE skill IS NOT NULL"
    )
    op.drop_column("fm_task", "skill", schema=S)
    op.drop_constraint(op.f("ck_fm_task_run_status"), "fm_task_run", schema=S, type_="check")
    op.create_check_constraint(
        op.f("ck_fm_task_run_status"),
        "fm_task_run",
        "status IN ('queued', 'running', 'complete', 'partial', 'failed', 'skipped')",
        schema=S,
    )


def downgrade() -> None:
    op.execute(f"UPDATE {S}.fm_task_run SET status = 'complete' WHERE status = 'partial'")
    op.drop_constraint(op.f("ck_fm_task_run_status"), "fm_task_run", schema=S, type_="check")
    op.create_check_constraint(
        op.f("ck_fm_task_run_status"),
        "fm_task_run",
        "status IN ('queued', 'running', 'complete', 'failed', 'skipped')",
        schema=S,
    )
    op.add_column("fm_task", sa.Column("skill", sa.String(64), nullable=True), schema=S)
    op.execute(f"UPDATE {S}.fm_task SET skill = skills -> 0 ->> 'slug' WHERE jsonb_array_length(skills) > 0")
    op.drop_column("fm_task", "revision", schema=S)
    op.drop_column("fm_task", "skills", schema=S)

    op.execute(f"DROP TRIGGER IF EXISTS fm_skill_version_frozen ON {S}.fm_skill_version")
    op.execute(f"DROP FUNCTION IF EXISTS {S}.fm_skill_version_frozen()")
    op.drop_table("fm_skill_version", schema=S)
    op.drop_table("fm_skill", schema=S)
