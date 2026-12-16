"""Reads and writes of the ``billing`` schema (``BillingStore``).

The writes are the journal's: ``ensure_grant`` (the month's credits, once), ``settle`` (an operation, its calls and its
spend in one transaction, once per key), ``refuse`` (an operation refused for lack of credits, no spend) and ``adjust``
(an administrator's change of the month's credits). Every amount is credits (``Decimal``, two decimals).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import Date, case, cast, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from data.billing.engine import build_engine, resolve_billing_url, session_factory
from data.billing.models import SCHEMA, Account, Call, Entry, MeterRate, Operation, RateCard

IST = "Asia/Kolkata"
ZERO = Decimal("0")


@dataclass(frozen=True)
class CallRecord:
    """One AI model call or embedding search, priced."""

    seq: int
    meter: str
    level: str
    credits: Decimal
    at: datetime
    step: str | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    estimated: bool = False


@dataclass(frozen=True)
class OperationRecord:
    """A piece of AI work, priced, ready to be written."""

    key: str
    feature: str
    month: str
    started_at: datetime
    finished_at: datetime
    status: str = "settled"
    ref_id: str | None = None
    group_id: str | None = None
    actor: str | None = None
    actor_id: str | None = None
    level: str | None = None
    calls: int = 0
    searches: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    credits: Decimal = ZERO
    rate_version: int | None = None
    detail: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Balance:
    """A month of an account: granted (+ adjusted) less spent."""

    month: str
    granted: Decimal
    adjusted: Decimal
    spent: Decimal

    @property
    def total(self) -> Decimal:
        return self.granted + self.adjusted

    @property
    def left(self) -> Decimal:
        return self.total - self.spent


class BillingStore:
    """The ledger over one engine."""

    def __init__(self, sessions: sessionmaker[Session], engine: Engine | None = None) -> None:
        self.sessions = sessions
        self.engine = engine

    @classmethod
    def from_url(cls, url: str | None = None, *, application_name: str = "billing") -> BillingStore | None:
        """Store on ``url`` (default ``BF_BILLING_DB_URL``); None when the ledger is off. No connection is opened."""
        resolved = resolve_billing_url(url)
        if resolved is None:
            return None
        engine = build_engine(resolved, application_name=application_name)
        return cls(session_factory(engine), engine)

    def dispose(self) -> None:
        if self.engine is not None:
            self.engine.dispose()

    # ------------------------------------------------------------------------------------------------ accounts, rates

    def account(self, account_id: str) -> Account | None:
        with self.sessions() as session:
            return session.get(Account, account_id)

    def rate_card(self, at: datetime) -> tuple[RateCard, list[MeterRate]] | None:
        """The version in force at ``at`` (the latest whose ``effective_from`` is not later) and its rates."""
        with self.sessions() as session:
            card = session.scalars(
                select(RateCard).where(RateCard.effective_from <= at).order_by(RateCard.version.desc()).limit(1)
            ).first()
            if card is None:
                return None
            rates = list(session.scalars(select(MeterRate).where(MeterRate.version == card.version)))
            return card, rates

    def latest_rate_card(self) -> tuple[RateCard, list[MeterRate]] | None:
        with self.sessions() as session:
            card = session.scalars(select(RateCard).order_by(RateCard.version.desc()).limit(1)).first()
            if card is None:
                return None
            rates = list(session.scalars(select(MeterRate).where(MeterRate.version == card.version)))
            return card, rates

    def add_rate_card(
        self, rates_hash: str, rates: Sequence[Mapping[str, Any]], *, effective_from: datetime, note: str = ""
    ) -> int:
        """A new version with ``rates`` (``meter``, ``level``, ``per_1k_input``, ``per_1k_output``, ``per_unit``,
        ``minimum``); returns its number. Versions are numbered under a table lock, so two processes starting at once
        cannot take the same number; the second finds the first's hash and adds nothing."""
        with self.sessions.begin() as session:
            session.execute(text(f"LOCK TABLE {SCHEMA}.rate_card IN EXCLUSIVE MODE"))
            latest = session.scalars(select(RateCard).order_by(RateCard.version.desc()).limit(1)).first()
            if latest is not None and latest.rates_hash == rates_hash:
                return latest.version
            version = (latest.version if latest else 0) + 1
            session.add(RateCard(version=version, effective_from=effective_from, rates_hash=rates_hash, note=note))
            session.flush()
            for rate in rates:
                session.add(MeterRate(version=version, **dict(rate)))
            return version

    # ---------------------------------------------------------------------------------------------------- journal

    def ensure_grant(self, account_id: str, month: str, at: datetime, *, note: str = "") -> bool:
        """Grant the month's credits (the account's ``monthly_credits``) once; True when this call granted them."""
        with self.sessions.begin() as session:
            account = session.get(Account, account_id)
            if account is None:
                raise KeyError(f"no billing account {account_id!r}")
            statement = (
                insert(Entry)
                .values(
                    account_id=account_id,
                    month=month,
                    at=at,
                    kind="grant",
                    credits=account.monthly_credits,
                    note=note or f"Monthly credits for {month}",
                )
                .on_conflict_do_nothing(index_elements=["account_id", "month"], index_where=text("kind = 'grant'"))
                .returning(Entry.id)
            )
            return session.execute(statement).first() is not None

    def settle(self, account_id: str, op: OperationRecord, calls: Iterable[CallRecord]) -> bool:
        """Write the operation, its calls and its spend in one transaction; False (nothing written) when the key is
        already recorded, so a replay is harmless."""
        with self.sessions.begin() as session:
            op_id = session.execute(
                insert(Operation)
                .values(account_id=account_id, **_op_values(op))
                .on_conflict_do_nothing(index_elements=["account_id", "key"])
                .returning(Operation.id)
            ).scalar()
            if op_id is None:
                return False
            for call in calls:
                session.add(Call(operation_id=op_id, **call.__dict__))
            if op.status == "settled" and op.credits > ZERO:
                session.add(
                    Entry(
                        account_id=account_id,
                        month=op.month,
                        at=op.finished_at,
                        kind="spend",
                        credits=-op.credits,
                        operation_id=op_id,
                        actor=op.actor,
                    )
                )
            return True

    def adjust(self, account_id: str, month: str, credits: Decimal, *, at: datetime, actor: str, note: str) -> None:
        """An administrator's change of the month's credits (+ raises, − cuts)."""
        with self.sessions.begin() as session:
            session.add(
                Entry(account_id=account_id, month=month, at=at, kind="adjust", credits=credits, actor=actor, note=note)
            )

    def balance(self, account_id: str, month: str) -> Balance:
        with self.sessions() as session:
            rows = session.execute(
                select(Entry.kind, func.coalesce(func.sum(Entry.credits), 0))
                .where(Entry.account_id == account_id, Entry.month == month)
                .group_by(Entry.kind)
            ).all()
        sums = {kind: Decimal(value) for kind, value in rows}
        return Balance(
            month=month,
            granted=sums.get("grant", ZERO),
            adjusted=sums.get("adjust", ZERO),
            spent=-sums.get("spend", ZERO),
        )

    def entries(self, account_id: str, month: str, *, kinds: Sequence[str] = ("grant", "adjust")) -> list[Entry]:
        with self.sessions() as session:
            return list(
                session.scalars(
                    select(Entry)
                    .where(Entry.account_id == account_id, Entry.month == month, Entry.kind.in_(kinds))
                    .order_by(Entry.at, Entry.id)
                )
            )

    # ------------------------------------------------------------------------------------------------------ reads

    def summary(self, account_id: str, month: str) -> dict[str, list[tuple[Any, ...]]]:
        """The month by feature (feature, settled count, refused count, credits), by IST day (date, credits) and by
        person (actor, count, credits)."""
        day = cast(func.timezone(IST, Operation.finished_at), Date)
        mine = (Operation.account_id == account_id, Operation.month == month)
        settled = case((Operation.status == "settled", 1), else_=0)
        refused = case((Operation.status == "refused", 1), else_=0)
        with self.sessions() as session:
            by_feature = session.execute(
                select(
                    Operation.feature,
                    func.sum(settled),
                    func.sum(refused),
                    func.coalesce(func.sum(Operation.credits), 0),
                )
                .where(*mine)
                .group_by(Operation.feature)
            ).all()
            by_day = session.execute(
                select(day, func.coalesce(func.sum(Operation.credits), 0))
                .where(*mine, Operation.status == "settled")
                .group_by(day)
                .order_by(day)
            ).all()
            by_actor = session.execute(
                select(Operation.actor, func.count(), func.coalesce(func.sum(Operation.credits), 0))
                .where(*mine, Operation.status == "settled")
                .group_by(Operation.actor)
                .order_by(func.sum(Operation.credits).desc())
            ).all()
        return {
            "by_feature": [tuple(r) for r in by_feature],
            "by_day": [(d if isinstance(d, date) else d, Decimal(c)) for d, c in by_day],
            "by_actor": [tuple(r) for r in by_actor],
        }

    def typical(self, account_id: str, month: str, feature: str) -> dict[str, Decimal]:
        """Median credits of the month's settled operations of ``feature`` by level."""
        with self.sessions() as session:
            rows = session.execute(
                select(Operation.level, func.percentile_cont(0.5).within_group(Operation.credits))
                .where(
                    Operation.account_id == account_id,
                    Operation.month == month,
                    Operation.feature == feature,
                    Operation.status == "settled",
                )
                .group_by(Operation.level)
            ).all()
        return {level: Decimal(str(round(value, 2))) for level, value in rows if level}

    def operations(
        self,
        account_id: str,
        *,
        month: str | None = None,
        feature: str | None = None,
        group_id: str | None = None,
        actor_id: str | None = None,
        actor: str | None = None,
        before_id: int | None = None,
        limit: int = 50,
    ) -> list[Operation]:
        """Newest first; ``actor_id`` / ``actor`` limit them to one person's."""
        query = select(Operation).where(Operation.account_id == account_id)
        if month:
            query = query.where(Operation.month == month)
        if feature:
            query = query.where(Operation.feature == feature)
        if group_id:
            query = query.where(Operation.group_id == group_id)
        if actor_id:
            query = query.where(Operation.actor_id == actor_id)
        if actor:
            query = query.where(Operation.actor == actor)
        if before_id:
            query = query.where(Operation.id < before_id)
        with self.sessions() as session:
            return list(session.scalars(query.order_by(Operation.id.desc()).limit(max(1, min(limit, 500)))))

    def operation(self, account_id: str, key: str) -> tuple[Operation, list[Call]] | None:
        with self.sessions() as session:
            op = session.scalars(
                select(Operation).where(Operation.account_id == account_id, Operation.key == key)
            ).first()
            if op is None:
                return None
            calls = list(session.scalars(select(Call).where(Call.operation_id == op.id).order_by(Call.seq)))
            return op, calls

    def credits_for(self, account_id: str, keys: Iterable[str]) -> dict[str, Decimal]:
        """Credits of the settled operations among ``keys``."""
        wanted = sorted({k for k in keys if k})
        if not wanted:
            return {}
        with self.sessions() as session:
            rows = session.execute(
                select(Operation.key, Operation.credits).where(
                    Operation.account_id == account_id, Operation.key.in_(wanted), Operation.status == "settled"
                )
            ).all()
        return {key: Decimal(credits) for key, credits in rows}

    def step_credits(self, account_id: str, keys: Iterable[str]) -> dict[str, dict[str, Decimal]]:
        """Credits of each operation among ``keys`` by step label (calls without a step under "")."""
        wanted = sorted({k for k in keys if k})
        if not wanted:
            return {}
        with self.sessions() as session:
            rows = session.execute(
                select(Operation.key, func.coalesce(Call.step, ""), func.sum(Call.credits))
                .join(Call, Call.operation_id == Operation.id)
                .where(Operation.account_id == account_id, Operation.key.in_(wanted))
                .group_by(Operation.key, func.coalesce(Call.step, ""))
            ).all()
        out: dict[str, dict[str, Decimal]] = {}
        for key, step, credits in rows:
            out.setdefault(key, {})[step] = Decimal(credits)
        return out

    def group_credits(self, account_id: str, month: str, group_ids: Iterable[str]) -> dict[str, Decimal]:
        """The month's credits of each group (a scheduled job's runs)."""
        wanted = sorted({g for g in group_ids if g})
        if not wanted:
            return {}
        with self.sessions() as session:
            rows = session.execute(
                select(Operation.group_id, func.sum(Operation.credits))
                .where(
                    Operation.account_id == account_id,
                    Operation.month == month,
                    Operation.group_id.in_(wanted),
                    Operation.status == "settled",
                )
                .group_by(Operation.group_id)
            ).all()
        return {group: Decimal(credits) for group, credits in rows}


def _op_values(op: OperationRecord) -> dict[str, Any]:
    values = dict(op.__dict__)
    values["detail"] = dict(op.detail)
    return values
