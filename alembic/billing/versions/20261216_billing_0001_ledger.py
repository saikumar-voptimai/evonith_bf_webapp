"""The credits ledger: accounts, rate cards, operations, calls and the journal.

Revision ID: billing_0001
Revises:
Create Date: 2026-12-16

Schema ``billing`` (Neon only, separate from ``twin``; user decision 16 Dec 2026). ``account`` holds the two spenders
``plant`` and ``demo`` with 10,000 credits a month; ``rate_card`` / ``meter_rate`` the versions of the rates (written
by ``services.billing.sync_rates`` from ``config/billing.yml``); ``operation`` / ``call`` the AI work and its model
calls and embedding searches; ``entry`` the journal (grant, spend, adjust). ``operation``, ``call`` and ``entry`` are
written once: a trigger refuses an update or a delete.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "billing_0001"
down_revision = None
branch_labels = None
depends_on = None

S = "billing"
APPEND_ONLY = ("operation", "call", "entry")
MONTHLY_CREDITS = 10000


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


METERS = ("llm", "embedding_search")
LEVELS = ("Low", "Medium", "High", "any")
FEATURES = (
    "chat.question",
    "chat.skill",
    "job.run",
    "report.narrative",
    "optimiser.commentary",
    "feedback.review",
    "other",
)
TZ = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.execute(f"CREATE SCHEMA IF NOT EXISTS {S}")
    op.create_table(
        "account",
        sa.Column("id", sa.String(32), nullable=False),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("monthly_credits", sa.Numeric(14, 2), nullable=False),
        sa.Column("created_at", TZ, server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("monthly_credits >= 0", name=op.f("ck_account_monthly_credits")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_account")),
        schema=S,
    )
    op.create_table(
        "rate_card",
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("effective_from", TZ, nullable=False),
        sa.Column("rates_hash", sa.String(64), nullable=False),
        sa.Column("note", sa.Text(), server_default="", nullable=False),
        sa.Column("created_at", TZ, server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("version", name=op.f("pk_rate_card")),
        schema=S,
    )
    op.create_table(
        "meter_rate",
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("meter", sa.String(32), nullable=False),
        sa.Column("level", sa.String(16), nullable=False),
        sa.Column("per_1k_input", sa.Numeric(12, 4), server_default=sa.text("0"), nullable=False),
        sa.Column("per_1k_output", sa.Numeric(12, 4), server_default=sa.text("0"), nullable=False),
        sa.Column("per_unit", sa.Numeric(12, 4), server_default=sa.text("0"), nullable=False),
        sa.Column("minimum", sa.Numeric(12, 4), server_default=sa.text("0"), nullable=False),
        sa.CheckConstraint(_in("meter", METERS), name=op.f("ck_meter_rate_meter")),
        sa.CheckConstraint(_in("level", LEVELS), name=op.f("ck_meter_rate_level")),
        sa.CheckConstraint(
            "per_1k_input >= 0 AND per_1k_output >= 0 AND per_unit >= 0 AND minimum >= 0",
            name=op.f("ck_meter_rate_rates"),
        ),
        sa.ForeignKeyConstraint(["version"], [f"{S}.rate_card.version"], name=op.f("fk_meter_rate_version_rate_card")),
        sa.PrimaryKeyConstraint("version", "meter", "level", name=op.f("pk_meter_rate")),
        schema=S,
    )
    op.create_table(
        "operation",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("account_id", sa.String(32), nullable=False),
        sa.Column("key", sa.String(160), nullable=False),
        sa.Column("feature", sa.String(32), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("ref_id", sa.String(128), nullable=True),
        sa.Column("group_id", sa.String(128), nullable=True),
        sa.Column("actor", sa.String(128), nullable=True),
        sa.Column("actor_id", sa.String(64), nullable=True),
        sa.Column("level", sa.String(16), nullable=True),
        sa.Column("month", sa.String(7), nullable=False),
        sa.Column("calls", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("searches", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("input_tokens", sa.BigInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("output_tokens", sa.BigInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("credits", sa.Numeric(14, 2), server_default=sa.text("0"), nullable=False),
        sa.Column("rate_version", sa.Integer(), nullable=True),
        sa.Column("started_at", TZ, nullable=False),
        sa.Column("finished_at", TZ, nullable=False),
        sa.Column("detail", postgresql.JSONB(), server_default=sa.text("'{}'"), nullable=False),
        sa.CheckConstraint(_in("feature", FEATURES), name=op.f("ck_operation_feature")),
        sa.CheckConstraint(_in("status", ("settled", "refused")), name=op.f("ck_operation_status")),
        sa.CheckConstraint("credits >= 0 AND calls >= 0 AND searches >= 0", name=op.f("ck_operation_amounts")),
        sa.ForeignKeyConstraint(["account_id"], [f"{S}.account.id"], name=op.f("fk_operation_account_id_account")),
        sa.ForeignKeyConstraint(
            ["rate_version"], [f"{S}.rate_card.version"], name=op.f("fk_operation_rate_version_rate_card")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_operation")),
        sa.UniqueConstraint("account_id", "key", name=op.f("uq_operation_account_id_key")),
        schema=S,
    )
    op.create_index(
        "ix_operation_account_id_month_finished_at", "operation", ["account_id", "month", "finished_at"], schema=S
    )
    op.create_index("ix_operation_account_id_group_id", "operation", ["account_id", "group_id"], schema=S)
    op.create_table(
        "call",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("operation_id", sa.BigInteger(), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("meter", sa.String(32), nullable=False),
        sa.Column("step", sa.String(160), nullable=True),
        sa.Column("level", sa.String(16), nullable=False),
        sa.Column("model", sa.String(128), nullable=True),
        sa.Column("input_tokens", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("output_tokens", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("estimated", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("credits", sa.Numeric(14, 2), nullable=False),
        sa.Column("at", TZ, nullable=False),
        sa.CheckConstraint(_in("meter", METERS), name=op.f("ck_call_meter")),
        sa.CheckConstraint(_in("level", LEVELS), name=op.f("ck_call_level")),
        sa.CheckConstraint("credits >= 0", name=op.f("ck_call_credits")),
        sa.ForeignKeyConstraint(["operation_id"], [f"{S}.operation.id"], name=op.f("fk_call_operation_id_operation")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_call")),
        sa.UniqueConstraint("operation_id", "seq", name=op.f("uq_call_operation_id_seq")),
        schema=S,
    )
    op.create_table(
        "entry",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("account_id", sa.String(32), nullable=False),
        sa.Column("month", sa.String(7), nullable=False),
        sa.Column("at", TZ, nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("credits", sa.Numeric(14, 2), nullable=False),
        sa.Column("operation_id", sa.BigInteger(), nullable=True),
        sa.Column("actor", sa.String(128), nullable=True),
        sa.Column("note", sa.Text(), server_default="", nullable=False),
        sa.CheckConstraint(_in("kind", ("grant", "spend", "adjust")), name=op.f("ck_entry_kind")),
        sa.ForeignKeyConstraint(["account_id"], [f"{S}.account.id"], name=op.f("fk_entry_account_id_account")),
        sa.ForeignKeyConstraint(["operation_id"], [f"{S}.operation.id"], name=op.f("fk_entry_operation_id_operation")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_entry")),
        schema=S,
    )
    op.create_index("ix_entry_account_id_month", "entry", ["account_id", "month"], schema=S)
    op.create_index(
        "uq_entry_account_id_month_grant",
        "entry",
        ["account_id", "month"],
        unique=True,
        schema=S,
        postgresql_where=sa.text("kind = 'grant'"),
    )

    op.execute(
        f"""
        CREATE FUNCTION {S}.reject_change() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION '{S}.% rows are written once; % refused', TG_TABLE_NAME, TG_OP
                USING ERRCODE = 'restrict_violation';
        END
        $$
        """
    )
    for table in APPEND_ONLY:
        op.execute(
            f"CREATE TRIGGER {table}_append_only BEFORE UPDATE OR DELETE ON {S}.{table} "
            f"FOR EACH ROW EXECUTE FUNCTION {S}.reject_change()"
        )

    op.execute(
        f"INSERT INTO {S}.account (id, name, monthly_credits) VALUES "
        f"('plant', 'Plant (UAT and production)', {MONTHLY_CREDITS}), "
        f"('demo', 'Demo', {MONTHLY_CREDITS})"
    )


def downgrade() -> None:
    for table in APPEND_ONLY:
        op.execute(f"DROP TRIGGER IF EXISTS {table}_append_only ON {S}.{table}")
    op.execute(f"DROP FUNCTION IF EXISTS {S}.reject_change()")
    for table in ("entry", "call", "operation", "meter_rate", "rate_card", "account"):
        op.drop_table(table, schema=S)
