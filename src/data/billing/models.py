"""ORM models of the ``billing`` schema in Neon: the credits ledger of the AI work (user decision 16 Dec 2026).

A schema of its own, separate from ``twin``: its own declarative base, its own migrations (``alembic -n billing``), its
own URL (``BF_BILLING_DB_URL``), no foreign key into another schema. PostgreSQL only (Neon in use, a local server in the
tests). Credits only: no money anywhere.

| Table | Content |
|---|---|
| ``account`` | Who spends: ``plant`` (UAT, production) and ``demo`` (the demo laptop); the credits granted each month |
| ``rate_card`` | Versions of the rates; a change of ``config/billing.yml`` adds a version, older charges keep theirs |
| ``meter_rate`` | A version's rates: per 1,000 input / output tokens of a model call by level, per search |
| ``operation`` | One piece of AI work (question, skill, job run, report narrative, commentary, feedback check) |
| ``call`` | Its AI model calls and embedding searches, with the step they belong to and their credits |
| ``entry`` | The journal: the month's grant, each spend, an administrator's adjustment; the balance is their sum |

``operation``, ``call`` and ``entry`` are written once: the migration installs a trigger that refuses an update or a
delete. A month is the IST calendar month (``YYYY-MM``).
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SCHEMA = "billing"

NAMING = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

JSON_DOC = JSON().with_variant(JSONB(), "postgresql")
EMPTY_JSON = text("'{}'")
CREDITS = Numeric(14, 2)
RATE = Numeric(12, 4)

#: The accounts the migration creates.
ACCOUNTS = ("plant", "demo")
#: What a meter counts: an AI model call (tokens) or an embedding search (one per search).
METERS = ("llm", "embedding_search")
#: Reasoning levels (stored keys; shown Fast / Medium / High reasoning) and ``any`` for a search.
LEVELS = ("Low", "Medium", "High", "any")
#: The AI work an operation is.
FEATURES = (
    "chat.question",
    "chat.skill",
    "job.run",
    "report.narrative",
    "optimiser.commentary",
    "feedback.review",
    "other",
)
#: An operation that was charged, or refused because the month's credits were used up.
OPERATION_STATES = ("settled", "refused")
#: Journal entries: the month's grant, a spend, an administrator's adjustment.
ENTRY_KINDS = ("grant", "spend", "adjust")
#: Tables written once (trigger ``reject_change``).
APPEND_ONLY = ("operation", "call", "entry")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class BillingBase(DeclarativeBase):
    metadata = MetaData(schema=SCHEMA, naming_convention=NAMING)
    type_annotation_map = {datetime: DateTime(timezone=True), dict[str, Any]: JSON_DOC}


class Account(BillingBase):
    """A spender of credits with its monthly grant."""

    __tablename__ = "account"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    monthly_credits: Mapped[Decimal] = mapped_column(CREDITS)
    created_at: Mapped[datetime] = mapped_column(server_default=text("now()"))

    __table_args__ = (CheckConstraint("monthly_credits >= 0", name="monthly_credits"),)


class RateCard(BillingBase):
    """A version of the rates, in force from ``effective_from``."""

    __tablename__ = "rate_card"

    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    effective_from: Mapped[datetime]
    #: SHA-256 of the rates as configured: ``sync_rates`` adds a version only when it changes.
    rates_hash: Mapped[str] = mapped_column(String(64))
    note: Mapped[str] = mapped_column(Text, default="", server_default="")
    created_at: Mapped[datetime] = mapped_column(server_default=text("now()"))


class MeterRate(BillingBase):
    """One rate of a version. An AI model call costs ``per_1k_input`` × input tokens / 1,000 + ``per_1k_output`` ×
    output tokens / 1,000, at least ``minimum``; a search costs ``per_unit``."""

    __tablename__ = "meter_rate"

    version: Mapped[int] = mapped_column(ForeignKey(f"{SCHEMA}.rate_card.version"), primary_key=True)
    meter: Mapped[str] = mapped_column(String(32), primary_key=True)
    level: Mapped[str] = mapped_column(String(16), primary_key=True)
    per_1k_input: Mapped[Decimal] = mapped_column(RATE, default=0, server_default=text("0"))
    per_1k_output: Mapped[Decimal] = mapped_column(RATE, default=0, server_default=text("0"))
    per_unit: Mapped[Decimal] = mapped_column(RATE, default=0, server_default=text("0"))
    minimum: Mapped[Decimal] = mapped_column(RATE, default=0, server_default=text("0"))

    __table_args__ = (
        CheckConstraint(_in("meter", METERS), name="meter"),
        CheckConstraint(_in("level", LEVELS), name="level"),
        CheckConstraint("per_1k_input >= 0 AND per_1k_output >= 0 AND per_unit >= 0 AND minimum >= 0", name="rates"),
    )


class Operation(BillingBase):
    """One piece of AI work and what it cost. ``key`` names it from the ids of the app (``chat:<conversation>:<turn>``,
    ``fmrun:<run>``, ``report:<job>``, ``commentary:<job>``, ``feedback:<feedback id>``): the views look the credits
    up by it. ``group_id`` gathers operations (a scheduled job's runs, a conversation's questions)."""

    __tablename__ = "operation"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    account_id: Mapped[str] = mapped_column(ForeignKey(f"{SCHEMA}.account.id"))
    key: Mapped[str] = mapped_column(String(160))
    feature: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))
    ref_id: Mapped[str | None] = mapped_column(String(128))
    group_id: Mapped[str | None] = mapped_column(String(128))
    actor: Mapped[str | None] = mapped_column(String(128))
    actor_id: Mapped[str | None] = mapped_column(String(64))
    level: Mapped[str | None] = mapped_column(String(16))
    month: Mapped[str] = mapped_column(String(7))
    calls: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    searches: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    input_tokens: Mapped[int] = mapped_column(BigInteger, default=0, server_default=text("0"))
    output_tokens: Mapped[int] = mapped_column(BigInteger, default=0, server_default=text("0"))
    credits: Mapped[Decimal] = mapped_column(CREDITS, default=0, server_default=text("0"))
    rate_version: Mapped[int | None] = mapped_column(ForeignKey(f"{SCHEMA}.rate_card.version"))
    started_at: Mapped[datetime]
    finished_at: Mapped[datetime]
    #: Title of the work, its steps' labels, the reason of a refusal.
    detail: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=EMPTY_JSON)

    __table_args__ = (
        UniqueConstraint("account_id", "key"),
        CheckConstraint(_in("feature", FEATURES), name="feature"),
        CheckConstraint(_in("status", OPERATION_STATES), name="status"),
        CheckConstraint("credits >= 0 AND calls >= 0 AND searches >= 0", name="amounts"),
        Index("ix_operation_account_id_month_finished_at", "account_id", "month", "finished_at"),
        Index("ix_operation_account_id_group_id", "account_id", "group_id"),
    )


class Call(BillingBase):
    """An AI model call or an embedding search of an operation. ``model`` is kept for the record and never shown."""

    __tablename__ = "call"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    operation_id: Mapped[int] = mapped_column(ForeignKey(f"{SCHEMA}.operation.id"))
    seq: Mapped[int] = mapped_column(Integer)
    meter: Mapped[str] = mapped_column(String(32))
    step: Mapped[str | None] = mapped_column(String(160))
    level: Mapped[str] = mapped_column(String(16))
    model: Mapped[str | None] = mapped_column(String(128))
    input_tokens: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    #: The tokens are estimated (characters / 4): the provider gave no count.
    estimated: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"))
    credits: Mapped[Decimal] = mapped_column(CREDITS)
    at: Mapped[datetime]

    __table_args__ = (
        UniqueConstraint("operation_id", "seq"),
        CheckConstraint(_in("meter", METERS), name="meter"),
        CheckConstraint(_in("level", LEVELS), name="level"),
        CheckConstraint("credits >= 0", name="credits"),
    )


class Entry(BillingBase):
    """A line of the journal. ``credits`` is signed: + for a grant or a raise, − for a spend or a cut."""

    __tablename__ = "entry"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    account_id: Mapped[str] = mapped_column(ForeignKey(f"{SCHEMA}.account.id"))
    month: Mapped[str] = mapped_column(String(7))
    at: Mapped[datetime]
    kind: Mapped[str] = mapped_column(String(16))
    credits: Mapped[Decimal] = mapped_column(CREDITS)
    operation_id: Mapped[int | None] = mapped_column(ForeignKey(f"{SCHEMA}.operation.id"))
    actor: Mapped[str | None] = mapped_column(String(128))
    note: Mapped[str] = mapped_column(Text, default="", server_default="")

    __table_args__ = (
        CheckConstraint(_in("kind", ENTRY_KINDS), name="kind"),
        Index("ix_entry_account_id_month", "account_id", "month"),
        #: One grant per account and month.
        Index(
            "uq_entry_account_id_month_grant",
            "account_id",
            "month",
            unique=True,
            postgresql_where=text("kind = 'grant'"),
        ),
    )
