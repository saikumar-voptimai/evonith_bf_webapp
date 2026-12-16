"""Credits for the AI work (user decisions 16 Dec 2026): pricing, the monthly budget, the ledger sink and the views.

Every completed AI model call and every embedding search of the Svelte app's AI work is counted by
``agents.llm.meter`` on the operation it belongs to (a question, a skill, a scheduled-job run, a report narrative, an
optimiser commentary, a feedback check). ``install()`` (API and worker start) puts a ``LedgerSink`` behind the meter:
it prices each finished operation with the rate card in force (``config/billing.yml``: credits per 1,000 input and
output tokens by reasoning level, a fixed amount per search) and writes it to the ledger, the Neon schema ``billing``
(``data.billing``), in one transaction with its spend. With ``mode: enforce`` it refuses new AI work once the month's
credits are used up (``meter.CreditsUsedUp``); work already started always finishes.

The ledger is in Neon only. A write Neon cannot take waits in memory and is tried again every ``retry_s`` seconds
(lost when the process stops first); the AI work never waits for, or fails on, the ledger. The month is the IST
calendar month; its grant (the account's ``monthly_credits``, 10,000) is written on first use.

Views: ``summary`` (the badge), ``credits_view`` (the AI control page's Credits tab), ``operations`` /
``operation_detail`` (what each piece of work cost, by call and step: no model names), ``rates_view``; lookups
``credits_for`` / ``step_credits`` / ``group_credits`` give the credits shown under answers, runs, reports and
commentaries. Credits only: no money anywhere.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, Field

from agents.llm import meter
from data.billing.models import FEATURES, Entry
from data.billing.repository import BillingStore, CallRecord, OperationRecord
from services.model_names import level_label
from utils import demo

log = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
CONFIG = Path(__file__).resolve().parents[1] / "config" / "billing.yml"
CENT = Decimal("0.01")
ZERO = Decimal("0")
MODE_ENV = "BF_BILLING_MODE"
ACCOUNT_ENV = "BF_BILLING_ACCOUNT"
MODES = ("enforce", "shadow", "off")
LEVELS = ("Low", "Medium", "High")
#: How a search is named in the views (the meter keeps its kind in ``call.model``).
SEARCH_LABELS = {"knowledge_docs": "Document search", "shift_history": "Shift-history search"}
#: Charges kept in memory at most while Neon cannot be reached.
MAX_PENDING = 10_000


# ---------------------------------------------------------------------------------------------------------- settings


@dataclass(frozen=True)
class LlmRate:
    per_1k_input: Decimal
    per_1k_output: Decimal
    minimum: Decimal


@dataclass(frozen=True)
class Settings:
    mode: str
    account: str
    notices: tuple[float, ...]
    llm: Mapping[str, LlmRate]
    search_per_unit: Decimal
    features: Mapping[str, str]
    retry_s: float
    balance_cache_s: float


def _dec(value: Any) -> Decimal:
    return Decimal(str(value if value is not None else 0))


@lru_cache(maxsize=4)
def _file_settings(path: str) -> Settings:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    rates = raw.get("rates") or {}
    llm = {
        level: LlmRate(_dec(r.get("per_1k_input")), _dec(r.get("per_1k_output")), _dec(r.get("minimum")))
        for level, r in (rates.get("llm") or {}).items()
    }
    missing = [level for level in LEVELS if level not in llm]
    if missing:
        raise ValueError(f"{path}: rates.llm has no rate for {', '.join(missing)}")
    return Settings(
        mode=str(raw.get("mode") or "enforce").lower(),
        account=str(raw.get("account") or "plant"),
        notices=tuple(float(n) for n in (raw.get("notices") or (50, 80, 100))),
        llm=llm,
        search_per_unit=_dec((rates.get("embedding_search") or {}).get("per_unit")),
        features={str(k): str(v) for k, v in (raw.get("features") or {}).items()},
        retry_s=float(raw.get("retry_s") or 30),
        balance_cache_s=float(raw.get("balance_cache_s") or 30),
    )


def settings(path: Path | str = CONFIG) -> Settings:
    """``config/billing.yml`` with ``BF_BILLING_MODE`` laid over its mode."""
    loaded = _file_settings(str(path))
    mode = os.environ.get(MODE_ENV, "").strip().lower()
    return replace(loaded, mode=mode) if mode in MODES else loaded


def account_id() -> str:
    """``demo`` in demo mode (a demo never spends the plant's credits), else ``BF_BILLING_ACCOUNT`` or the config's."""
    if demo.enabled():
        return "demo"
    return os.environ.get(ACCOUNT_ENV, "").strip() or settings().account


def feature_label(feature: str) -> str:
    return settings().features.get(feature) or feature


def month_of(at: datetime) -> str:
    """The IST calendar month ``YYYY-MM`` of ``at``."""
    return at.astimezone(IST).strftime("%Y-%m")


def next_month_start(month: str) -> datetime:
    """00:00 IST of the 1st of the month after ``month``."""
    year, mon = (int(x) for x in month.split("-"))
    year, mon = (year + 1, 1) if mon == 12 else (year, mon + 1)
    return datetime(year, mon, 1, tzinfo=IST)


# ----------------------------------------------------------------------------------------------------------- pricing


@dataclass(frozen=True)
class RateCard:
    """The rates in force and their version in the ledger (None until written there)."""

    version: int | None
    llm: Mapping[str, LlmRate]
    search_per_unit: Decimal


def rate_card_from(cfg: Settings, version: int | None = None) -> RateCard:
    return RateCard(version, cfg.llm, cfg.search_per_unit)


def rate_rows(cfg: Settings) -> list[dict[str, Any]]:
    """The ``meter_rate`` rows of the configured rates."""
    rows: list[dict[str, Any]] = [
        {
            "meter": "llm",
            "level": level,
            "per_1k_input": rate.per_1k_input,
            "per_1k_output": rate.per_1k_output,
            "per_unit": ZERO,
            "minimum": rate.minimum,
        }
        for level, rate in sorted(cfg.llm.items())
    ]
    rows.append(
        {
            "meter": "embedding_search",
            "level": "any",
            "per_1k_input": ZERO,
            "per_1k_output": ZERO,
            "per_unit": cfg.search_per_unit,
            "minimum": ZERO,
        }
    )
    return rows


def rates_hash(rows: Iterable[Mapping[str, Any]]) -> str:
    canonical = json.dumps([{k: str(v) for k, v in sorted(r.items())} for r in rows], sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def call_credits(call: meter.MeteredCall, card: RateCard) -> Decimal:
    """Credits of one call: a search its fixed amount; a model call its tokens at its level's rates, at least the
    minimum. Rounded to 0.01 (half up)."""
    if call.meter == "embedding_search":
        return card.search_per_unit.quantize(CENT, ROUND_HALF_UP)
    rate = card.llm.get(call.level) or card.llm["Medium"]
    raw = (
        Decimal(call.input_tokens) / 1000 * rate.per_1k_input + Decimal(call.output_tokens) / 1000 * rate.per_1k_output
    )
    return max(raw, rate.minimum).quantize(CENT, ROUND_HALF_UP)


def _short(value: str | None, limit: int) -> str | None:
    return None if value is None else value[:limit]


def price(op: meter.Operation, card: RateCard) -> tuple[OperationRecord, list[CallRecord]]:
    """The operation and its calls as the ledger records them."""
    calls: list[CallRecord] = []
    total = ZERO
    for seq, call in enumerate(op.calls, start=1):
        credits = call_credits(call, card)
        total += credits
        calls.append(
            CallRecord(
                seq=seq,
                meter=call.meter,
                level=call.level,
                credits=credits,
                at=call.at,
                step=_short(call.step, 160),
                model=_short(call.model, 128),
                input_tokens=call.input_tokens,
                output_tokens=call.output_tokens,
                estimated=call.estimated,
            )
        )
    finished = op.finished_at or meter.now()
    llm_levels = [c.level for c in op.calls if c.meter == "llm"]
    record = OperationRecord(
        key=op.key[:160],
        feature=op.feature if op.feature in FEATURES else "other",
        month=month_of(finished),
        started_at=op.started_at,
        finished_at=finished,
        ref_id=_short(op.ref_id, 128),
        group_id=_short(op.group_id, 128),
        actor=_short(op.actor, 128),
        actor_id=_short(op.actor_id, 64),
        level=op.level or (llm_levels[0] if llm_levels else None),
        calls=op.llm_calls,
        searches=op.searches,
        input_tokens=sum(c.input_tokens for c in op.calls if c.meter == "llm"),
        output_tokens=sum(c.output_tokens for c in op.calls if c.meter == "llm"),
        credits=total,
        rate_version=card.version,
        detail=dict(op.detail),
    )
    return record, calls


# -------------------------------------------------------------------------------------------------------------- sink


class LedgerSink:
    """Prices finished operations, writes them to the ledger, refuses new work when the month is used up."""

    def __init__(self, store: BillingStore, account: str, cfg: Settings | None = None, *, clock=meter.now) -> None:
        self.store = store
        self.account = account
        self.cfg = cfg or settings()
        self.clock = clock
        self.card = rate_card_from(self.cfg)
        self._pending: deque[tuple[OperationRecord, list[CallRecord]]] = deque(maxlen=MAX_PENDING)
        self._lock = threading.Lock()
        self._balance: tuple[str, float, Decimal] | None = None
        self._granted: set[str] = set()
        self._stop = threading.Event()
        self._retry: threading.Thread | None = None

    # rates, balance

    def sync_rates(self) -> int:
        """Write the configured rates as a new rate-card version when they changed; use that version."""
        rows = rate_rows(self.cfg)
        version = self.store.add_rate_card(
            rates_hash(rows), rows, effective_from=self.clock(), note="config/billing.yml"
        )
        self.card = rate_card_from(self.cfg, version)
        return version

    def _ensure_grant(self, month: str) -> None:
        if month in self._granted:
            return
        self.store.ensure_grant(self.account, month, self.clock())
        self._granted.add(month)

    def left(self) -> Decimal | None:
        """The month's credits left (reused for ``balance_cache_s``); None when the ledger cannot be read."""
        month = month_of(self.clock())
        with self._lock:
            cached = self._balance
        if cached is not None and cached[0] == month and time.monotonic() - cached[1] < self.cfg.balance_cache_s:
            return cached[2]
        try:
            self._ensure_grant(month)
            left = self.store.balance(self.account, month).left
        except Exception as exc:  # noqa: BLE001 - work goes on without the ledger
            log.warning("billing: balance not read: %s: %s", type(exc).__name__, exc)
            return None
        with self._lock:
            self._balance = (month, time.monotonic(), left)
        return left

    def forget_balance(self) -> None:
        with self._lock:
            self._balance = None

    # meter.Sink

    def allow(self, op: meter.Operation) -> None:
        if self.cfg.mode != "enforce":
            return
        left = self.left()
        if left is None or left > ZERO:
            return
        at = self.clock()
        record = OperationRecord(
            key=f"refused:{uuid.uuid4().hex[:12]}:{op.key}"[:160],
            feature=op.feature if op.feature in FEATURES else "other",
            status="refused",
            month=month_of(at),
            started_at=op.started_at,
            finished_at=at,
            ref_id=_short(op.ref_id, 128),
            group_id=_short(op.group_id, 128),
            actor=_short(op.actor, 128),
            actor_id=_short(op.actor_id, 64),
            level=op.level,
            detail={**op.detail, "reason": "credits used up", "key": op.key},
        )
        self._write(record, [])
        raise meter.CreditsUsedUp()

    def settle(self, op: meter.Operation) -> None:
        if self.cfg.mode == "off" or not op.calls:
            return
        record, calls = price(op, self.card)
        op.credits = float(record.credits)
        self._write(record, calls)
        with self._lock:
            if self._balance is not None and self._balance[0] == record.month:
                month, at, left = self._balance
                self._balance = (month, at, left - record.credits)

    # writes

    def _write(self, record: OperationRecord, calls: list[CallRecord]) -> None:
        try:
            self._ensure_grant(record.month)
            self.store.settle(self.account, record, calls)
        except Exception as exc:  # noqa: BLE001 - kept in memory and written later
            log.warning(
                "billing: %s kept in memory, the ledger did not take it: %s: %s", record.key, type(exc).__name__, exc
            )
            with self._lock:
                self._pending.append((record, calls))
            self._start_retry()

    def pending(self) -> int:
        with self._lock:
            return len(self._pending)

    def flush(self) -> int:
        """Write the charges kept in memory, oldest first; stop at the first the ledger refuses. Returns how many were
        written."""
        written = 0
        while True:
            with self._lock:
                if not self._pending:
                    return written
                record, calls = self._pending[0]
            try:
                self._ensure_grant(record.month)
                self.store.settle(self.account, record, calls)
            except Exception as exc:  # noqa: BLE001 - tried again later
                log.info("billing: ledger still not reachable (%s); %d waiting", type(exc).__name__, self.pending())
                return written
            with self._lock:
                if self._pending and self._pending[0][0] is record:
                    self._pending.popleft()
            written += 1

    def _start_retry(self) -> None:
        with self._lock:
            if self._retry is not None and self._retry.is_alive():
                return
            self._retry = threading.Thread(target=self._retry_loop, name="billing-retry", daemon=True)
            self._retry.start()

    def _retry_loop(self) -> None:
        while not self._stop.wait(self.cfg.retry_s):
            self.flush()
            if not self.pending():
                return

    def close(self) -> None:
        self._stop.set()


# --------------------------------------------------------------------------------------------------- process state

_UNSET = object()
_STORE: Any = _UNSET
_SINK: LedgerSink | None = None
_STATE = threading.Lock()


def ledger(application_name: str = "billing") -> BillingStore | None:
    """The process's ledger (``BF_BILLING_DB_URL``), opened once; None when off or not configured."""
    global _STORE
    with _STATE:
        if _STORE is _UNSET:
            try:
                _STORE = None if settings().mode == "off" else BillingStore.from_url(application_name=application_name)
            except Exception as exc:  # noqa: BLE001 - a bad URL turns the credits off, not the app
                log.error("billing: ledger not opened: %s", exc)
                _STORE = None
        return _STORE


def install(application_name: str = "billing") -> LedgerSink | None:
    """Put the ledger behind the meter (API and worker start). Returns the sink, or None when the credits are off."""
    global _SINK
    store = ledger(application_name)
    if store is None:
        meter.set_sink(None)
        _SINK = None
        return None
    sink = LedgerSink(store, account_id())
    try:
        sink.sync_rates()
    except Exception as exc:  # noqa: BLE001 - priced at the configured rates until the ledger answers
        log.warning("billing: rate card not written: %s: %s", type(exc).__name__, exc)
    meter.set_sink(sink)
    _SINK = sink
    return sink


def sink() -> LedgerSink | None:
    return _SINK


def use(store: BillingStore | None, *, cfg: Settings | None = None, clock=meter.now) -> LedgerSink | None:
    """Tests: replace the ledger and the sink (None turns the credits off)."""
    global _STORE, _SINK
    with _STATE:
        _STORE = store
    if _SINK is not None:
        _SINK.close()
    _SINK = None if store is None else LedgerSink(store, account_id(), cfg, clock=clock)
    meter.set_sink(_SINK)
    return _SINK


def reset() -> None:
    """Tests: back to opening the ledger from the environment, no sink."""
    global _STORE, _SINK
    with _STATE:
        _STORE = _UNSET
    if _SINK is not None:
        _SINK.close()
    _SINK = None
    meter.set_sink(None)


def flush() -> int:
    """Write the charges waiting in memory (at API and worker shutdown; the sink also retries on its own thread)."""
    current = _SINK
    return current.flush() if current is not None else 0


def credits_of(calls: Iterable[meter.MeteredCall]) -> float | None:
    """Credits of some calls at the rates in force (a turn's share of its operation, shown under the answer); None
    when the credits are off. The sum of the calls' rounded credits, as the ledger records them."""
    current = _SINK
    if current is None or current.cfg.mode == "off":
        return None
    return float(sum((call_credits(c, current.card) for c in calls), ZERO))


def check(
    feature: str,
    *,
    actor: str | None = None,
    actor_id: str | None = None,
    level: str | None = None,
    detail: Mapping[str, Any] | None = None,
) -> None:
    """Refuse new AI work before anything is stored (a question, a job's run) when the month's credits are used up.

    Raises:
        meter.CreditsUsedUp: the work may not start (the refusal is recorded).
    """
    current = _SINK
    if current is None or meter.current() is not None:  # inside started work (a job's turn): it finishes
        return
    op = meter.Operation(
        key=f"{feature}:{uuid.uuid4().hex}",
        feature=feature,
        started_at=meter.now(),
        actor=actor,
        actor_id=actor_id,
        level=level,
        detail=dict(detail or {}),
    )
    current.allow(op)


# ------------------------------------------------------------------------------------------------------------- views

Status = Literal["ok", "notice", "warning", "used_up"]


class CreditsSummary(BaseModel):
    """The month's credits of the account in use (the SPA's badge)."""

    configured: bool = Field(description="False: the credits ledger is off or not configured; nothing is counted")
    mode: str = Field(description="enforce (refuse at 0), shadow (count only) or off")
    account: str
    month: str = Field(description="IST calendar month YYYY-MM")
    total: float = Field(description="Credits of the month: the grant and any administrator change")
    used: float
    left: float = Field(description="Credits left; 0 when used up (the balance may be slightly below 0)")
    pct_used: float
    status: Status
    resets_at: datetime | None = Field(None, description="When the next month's credits are granted (00:00 IST)")
    waiting: int = Field(0, description="Charges kept in memory while the ledger cannot be reached")


class FeatureUse(BaseModel):
    feature: str
    label: str
    times: int
    refused: int
    credits: float


class DayUse(BaseModel):
    date: date
    credits: float


class PersonUse(BaseModel):
    person: str
    times: int
    credits: float


class LevelRate(BaseModel):
    level: str = Field(description="Stored key: Low, Medium, High")
    label: str = Field(description="Fast, Medium, High reasoning")
    per_1k_input: float
    per_1k_output: float
    minimum: float
    typical_question: float | None = Field(None, description="Median credits of this month's questions at this level")


class RatesView(BaseModel):
    version: int | None
    levels: list[LevelRate]
    search_per_unit: float = Field(description="Credits of one embedding search (documents or shift history)")


class BudgetEntry(BaseModel):
    at: datetime
    kind: Literal["grant", "adjust"]
    credits: float
    actor: str | None
    note: str


class CreditsView(BaseModel):
    summary: CreditsSummary
    by_feature: list[FeatureUse]
    by_day: list[DayUse]
    by_person: list[PersonUse] | None = Field(None, description="Administrators only")
    rates: RatesView
    entries: list[BudgetEntry] = Field(description="The month's grant and administrator changes")


class OperationView(BaseModel):
    id: int
    key: str
    feature: str
    label: str
    status: Literal["settled", "refused"]
    at: datetime
    who: str | None
    level: str | None = Field(None, description="Fast, Medium or High reasoning")
    calls: int = Field(description="AI model calls")
    searches: int = Field(description="Embedding searches")
    credits: float
    title: str | None = None
    href: str | None = Field(None, description="Where the work is shown in the app")


class CallView(BaseModel):
    seq: int
    kind: str = Field(description="AI model call, Document search or Shift-history search")
    step: str | None
    level: str | None
    input_tokens: int
    output_tokens: int
    estimated: bool = Field(description="Tokens estimated from the characters: the provider gave no count")
    credits: float
    at: datetime


class StepCredits(BaseModel):
    step: str
    credits: float


class OperationDetail(OperationView):
    items: list[CallView]
    steps: list[StepCredits]


class OperationPage(BaseModel):
    operations: list[OperationView]
    next_before: int | None = Field(None, description="Pass as before= for the next page; null at the end")


def _f(value: Decimal | float | None) -> float:
    return float(value or 0)


def status_of(pct_used: float, left: float, notices: tuple[float, ...]) -> Status:
    notice, warning, used_up = (list(notices) + [50, 80, 100])[:3]
    if left <= 0 or pct_used >= used_up:
        return "used_up"
    if pct_used >= warning:
        return "warning"
    if pct_used >= notice:
        return "notice"
    return "ok"


def _not_configured(cfg: Settings) -> CreditsSummary:
    return CreditsSummary(
        configured=False,
        mode=cfg.mode,
        account=account_id(),
        month=month_of(meter.now()),
        total=0,
        used=0,
        left=0,
        pct_used=0,
        status="ok",
    )


def summary(store: BillingStore | None = None) -> CreditsSummary:
    """The month's credits of the account in use. Raises when the ledger cannot be read."""
    cfg = settings()
    store = store or ledger()
    if store is None:
        return _not_configured(cfg)
    account = account_id()
    month = month_of(meter.now())
    store.ensure_grant(account, month, meter.now())
    balance = store.balance(account, month)
    total, used = _f(balance.total), _f(balance.spent)
    left = total - used
    pct = round(100 * used / total, 1) if total > 0 else (100.0 if used > 0 else 0.0)
    current = _SINK
    return CreditsSummary(
        configured=True,
        mode=cfg.mode,
        account=account,
        month=month,
        total=round(total, 2),
        used=round(used, 2),
        left=round(max(left, 0.0), 2),
        pct_used=pct,
        status=status_of(pct, left, cfg.notices),
        resets_at=next_month_start(month),
        waiting=current.pending() if current is not None else 0,
    )


def rates_view(store: BillingStore | None = None, month: str | None = None) -> RatesView:
    cfg = settings()
    store = store or ledger()
    typical: dict[str, Decimal] = {}
    version = None
    if store is not None:
        try:
            typical = store.typical(account_id(), month or month_of(meter.now()), "chat.question")
            latest = store.latest_rate_card()
            version = latest[0].version if latest is not None else None
        except Exception as exc:  # noqa: BLE001 - the rates as configured
            log.warning("billing: rate card not read: %s", exc)
    levels = [
        LevelRate(
            level=level,
            label=level_label(level) or level,
            per_1k_input=_f(rate.per_1k_input),
            per_1k_output=_f(rate.per_1k_output),
            minimum=_f(rate.minimum),
            typical_question=_f(typical[level]) if level in typical else None,
        )
        for level, rate in ((lvl, cfg.llm[lvl]) for lvl in LEVELS)
    ]
    return RatesView(version=version, levels=levels, search_per_unit=_f(cfg.search_per_unit))


def _who(name: str | None) -> str | None:
    return demo.person(name) if demo.enabled() else name


def credits_view(*, admin: bool, month: str | None = None, store: BillingStore | None = None) -> CreditsView:
    """The Credits tab: the month by feature, by day and (administrators) by person, the rates, the budget entries."""
    store = store or ledger()
    cfg = settings()
    head = summary(store)
    if store is None:
        return CreditsView(summary=head, by_feature=[], by_day=[], rates=rates_view(None), entries=[])
    account = account_id()
    month = month or head.month
    data = store.summary(account, month)
    by_feature = [
        FeatureUse(feature=f, label=feature_label(f), times=int(n or 0), refused=int(r or 0), credits=round(_f(c), 2))
        for f, n, r, c in data["by_feature"]
    ]
    order = {f: i for i, f in enumerate(cfg.features)}
    by_feature.sort(key=lambda u: order.get(u.feature, 99))
    by_person = (
        [
            PersonUse(person=_who(actor) or "scheduler", times=int(n), credits=round(_f(c), 2))
            for actor, n, c in data["by_actor"]
        ]
        if admin
        else None
    )
    entries = [
        BudgetEntry(at=e.at, kind=e.kind, credits=_f(e.credits), actor=_who(e.actor), note=e.note)  # type: ignore[arg-type]
        for e in store.entries(account, month)
    ]
    return CreditsView(
        summary=head,
        by_feature=by_feature,
        by_day=[DayUse(date=d, credits=round(_f(c), 2)) for d, c in data["by_day"]],
        by_person=by_person,
        rates=rates_view(store, month),
        entries=entries,
    )


def _operation_view(op: Any) -> OperationView:
    detail = op.detail or {}
    return OperationView(
        id=op.id,
        key=op.key,
        feature=op.feature,
        label=feature_label(op.feature),
        status=op.status,
        at=op.finished_at,
        who=_who(op.actor),
        level=level_label(op.level),
        calls=op.calls,
        searches=op.searches,
        credits=_f(op.credits),
        title=detail.get("title"),
        href=detail.get("href"),
    )


def operations(
    *,
    actor_id: str | None,
    actor: str | None = None,
    month: str | None = None,
    feature: str | None = None,
    group_id: str | None = None,
    before: int | None = None,
    limit: int = 50,
    store: BillingStore | None = None,
) -> OperationPage:
    """Newest first; ``actor_id`` or ``actor`` (the username) limits them to one person's (both None: everyone's,
    for administrators)."""
    store = store or ledger()
    if store is None:
        return OperationPage(operations=[])
    rows = store.operations(
        account_id(),
        month=month,
        feature=feature,
        group_id=group_id,
        actor_id=actor_id,
        actor=actor,
        before_id=before,
        limit=limit + 1,
    )
    page = [_operation_view(r) for r in rows[:limit]]
    return OperationPage(operations=page, next_before=page[-1].id if len(rows) > limit and page else None)


def _call_kind(call: Any) -> str:
    if call.meter == "embedding_search":
        return SEARCH_LABELS.get(call.model or "", "Embedding search")
    return "AI model call"


def operation_detail(key: str, *, store: BillingStore | None = None) -> OperationDetail | None:
    """An operation with its calls and searches (never the model's name)."""
    store = store or ledger()
    if store is None:
        return None
    found = store.operation(account_id(), key)
    if found is None:
        return None
    op, calls = found
    steps: dict[str, Decimal] = {}
    for call in calls:
        steps[call.step or ""] = steps.get(call.step or "", ZERO) + Decimal(call.credits)
    return OperationDetail(
        **_operation_view(op).model_dump(),
        items=[
            CallView(
                seq=c.seq,
                kind=_call_kind(c),
                step=c.step,
                level=level_label(c.level) if c.level in LEVELS else None,
                input_tokens=c.input_tokens,
                output_tokens=c.output_tokens,
                estimated=c.estimated,
                credits=_f(c.credits),
                at=c.at,
            )
            for c in calls
        ],
        steps=[StepCredits(step=s, credits=_f(v)) for s, v in steps.items() if s],
    )


def operation_actor(key: str, *, store: BillingStore | None = None) -> str | None:
    """The username of the person whose work the operation was (None: the scheduler's, or not found)."""
    store = store or ledger()
    if store is None:
        return None
    found = store.operation(account_id(), key)
    return found[0].actor if found is not None else None


def set_month_credits(actor: Any, total: float, note: str, *, store: BillingStore | None = None) -> CreditsSummary:
    """Set this month's total credits (administrators): an ``adjust`` entry for the difference, with its audit row
    ``credits.budget`` in the twin store when there is one."""
    from services import audit
    from services.store import twin_store

    store = store or ledger()
    if store is None:
        raise RuntimeError("the credits ledger is not configured")
    account = account_id()
    at = meter.now()
    month = month_of(at)
    store.ensure_grant(account, month, at)
    before = store.balance(account, month)
    wanted = Decimal(str(total)).quantize(CENT, ROUND_HALF_UP)
    if wanted < ZERO:
        raise ValueError("the month's credits cannot be negative")
    delta = wanted - before.total
    text = (note or "").strip()[:500] or "Changed on the AI control page"
    if delta != ZERO:
        twin = twin_store()
        if twin is None:
            store.adjust(account, month, delta, at=at, actor=actor.name, note=text)
        else:
            with audit.admin_write(
                twin, actor, "credits.budget", "credits", f"{account}:{month}", target=store.sessions
            ) as write:
                write.before = {"total": float(before.total)}
                write.session.add(
                    Entry(
                        account_id=account,
                        month=month,
                        at=at,
                        kind="adjust",
                        credits=delta,
                        actor=actor.name,
                        note=text,
                    )
                )
                write.after = {"total": float(wanted), "note": text}
    current = _SINK
    if current is not None:
        current.forget_balance()
    return summary(store)


# ----------------------------------------------------------------------------------------------- lookups (views)


def credits_for(keys: Iterable[str]) -> dict[str, float]:
    """Credits of the settled operations among ``keys``; empty when the ledger is off or cannot be read."""
    store = ledger()
    wanted = [k for k in keys if k]
    if store is None or not wanted:
        return {}
    try:
        return {k: _f(v) for k, v in store.credits_for(account_id(), wanted).items()}
    except Exception as exc:  # noqa: BLE001 - shown without credits
        log.warning("billing: credits not read: %s", exc)
        return {}


def step_credits(keys: Iterable[str]) -> dict[str, dict[str, float]]:
    store = ledger()
    wanted = [k for k in keys if k]
    if store is None or not wanted:
        return {}
    try:
        return {
            k: {s: _f(v) for s, v in steps.items()} for k, steps in store.step_credits(account_id(), wanted).items()
        }
    except Exception as exc:  # noqa: BLE001
        log.warning("billing: step credits not read: %s", exc)
        return {}


def group_credits(group_ids: Iterable[str], month: str | None = None) -> dict[str, float]:
    """This month's credits of each group (a scheduled job's runs)."""
    store = ledger()
    wanted = [g for g in group_ids if g]
    if store is None or not wanted:
        return {}
    try:
        return {g: _f(v) for g, v in store.group_credits(account_id(), month or month_of(meter.now()), wanted).items()}
    except Exception as exc:  # noqa: BLE001
        log.warning("billing: job credits not read: %s", exc)
        return {}
