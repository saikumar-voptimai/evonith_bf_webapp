"""Credits for the AI work: pricing, the meter, the ledger sink, the ``billing`` schema and its views.

The worked examples of ``docs/ai_credits_and_feedback.md`` are checked here (a Medium question of three model calls is
1.08 credits, 0.43 at Fast, 4.31 at High reasoning; a search 0.10; the handover job's run 1.84).
"""

from __future__ import annotations

import threading
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.pool import NullPool

from agents.llm import meter
from agents.llm.llm_client import assemble_stream
from data.billing.models import SCHEMA, BillingBase
from data.billing.repository import BillingStore, CallRecord, OperationRecord
from services import billing
from tests.pg_server import fresh_database, needs_postgres, postgres_server

REPO = Path(__file__).resolve().parents[1]
CFG = billing.settings()
CARD = billing.rate_card_from(CFG, version=None)


def llm(level: str, tokens_in: int, tokens_out: int, step: str | None = None) -> meter.MeteredCall:
    return meter.MeteredCall(
        meter="llm", level=level, at=datetime.now(UTC), step=step, input_tokens=tokens_in, output_tokens=tokens_out
    )


QUESTION = [(9200, 180), (11400, 650), (12100, 900)]


# --------------------------------------------------------------------------------------------------------- pricing


@pytest.mark.parametrize(
    ("level", "credits", "total"),
    [
        ("Medium", ["0.26", "0.38", "0.44"], "1.08"),
        ("Low", ["0.10", "0.15", "0.18"], "0.43"),
        ("High", ["1.03", "1.53", "1.75"], "4.31"),
    ],
)
def test_a_question_costs_the_documented_credits(level: str, credits: list[str], total: str) -> None:
    calls = [llm(level, i, o) for i, o in QUESTION]
    assert [str(billing.call_credits(c, CARD)) for c in calls] == credits
    op = meter.Operation(key="chat:x:1", feature="chat.question", started_at=datetime.now(UTC), calls=calls)
    record, rows = billing.price(op, CARD)
    assert record.credits == Decimal(total)
    assert (record.calls, record.searches, record.input_tokens, record.output_tokens) == (3, 0, 32700, 1730)
    assert [r.seq for r in rows] == [1, 2, 3]


def test_a_search_costs_a_fixed_amount_and_a_tiny_call_the_minimum() -> None:
    search = meter.MeteredCall(meter="embedding_search", level="any", at=datetime.now(UTC), model="knowledge_docs")
    assert billing.call_credits(search, CARD) == Decimal("0.10")
    assert billing.call_credits(llm("Low", 100, 10), CARD) == Decimal("0.02")


def test_the_handover_run_costs_the_documented_credits_by_step() -> None:
    calls = [
        llm("Medium", 10500, 220, "Shift Pulse"),
        llm("Medium", 13800, 1100, "Shift Pulse"),
        llm("Medium", 10300, 200, "Thermal Watch"),
        llm("Medium", 12900, 950, "Thermal Watch"),
        llm("Medium", 6400, 700, "Combine the notes"),
    ]
    op = meter.Operation(key="fmrun:1", feature="job.run", started_at=datetime.now(UTC), calls=calls)
    record, rows = billing.price(op, CARD)
    by_step: dict[str, Decimal] = {}
    for row in rows:
        by_step[row.step or ""] = by_step.get(row.step or "", Decimal(0)) + row.credits
    assert by_step == {
        "Shift Pulse": Decimal("0.81"),
        "Thermal Watch": Decimal("0.76"),
        "Combine the notes": Decimal("0.27"),
    }
    assert record.credits == Decimal("1.84")


def test_the_month_is_the_ist_calendar_month() -> None:
    assert billing.month_of(datetime(2026, 11, 30, 18, 29, tzinfo=UTC)) == "2026-11"
    assert billing.month_of(datetime(2026, 11, 30, 18, 30, tzinfo=UTC)) == "2026-12"
    assert billing.next_month_start("2026-12") == datetime(2027, 1, 1, tzinfo=billing.IST)


def test_status_follows_the_notices() -> None:
    assert billing.status_of(10, 9000, (50, 80, 100)) == "ok"
    assert billing.status_of(55, 4500, (50, 80, 100)) == "notice"
    assert billing.status_of(85, 1500, (50, 80, 100)) == "warning"
    assert billing.status_of(100, 0, (50, 80, 100)) == "used_up"
    assert billing.status_of(99, -1, (50, 80, 100)) == "used_up"


# ----------------------------------------------------------------------------------------------------------- meter


class FakeSink:
    def __init__(self, refuse: bool = False) -> None:
        self.refuse = refuse
        self.settled: list[meter.Operation] = []

    def allow(self, op: meter.Operation) -> None:
        if self.refuse:
            raise meter.CreditsUsedUp()

    def settle(self, op: meter.Operation) -> None:
        self.settled.append(op)


@pytest.fixture
def sink():
    fake = FakeSink()
    meter.set_sink(fake)
    yield fake
    meter.set_sink(None)


def test_calls_go_to_the_bound_operation_and_a_nested_one_is_part_of_it(sink: FakeSink) -> None:
    with meter.operation("fmrun:1", "job.run", group_id="job-1") as run:
        with meter.step("Shift Pulse"), meter.operation("chat:c:1", "chat.question") as inner:
            assert inner is run
            meter.record_llm(level="Medium", model="x/y", usage={"prompt_tokens": 100, "completion_tokens": 20})
            meter.record_search("knowledge_docs", tokens=12)
        meter.record_llm(level="Medium", model="x/y", usage=SimpleNamespace(prompt_tokens=50, completion_tokens=5))
    assert [op.key for op in sink.settled] == ["fmrun:1"]
    assert [(c.meter, c.step) for c in run.calls] == [
        ("llm", "Shift Pulse"),
        ("embedding_search", "Shift Pulse"),
        ("llm", None),
    ]
    assert (run.llm_calls, run.searches) == (2, 1)


def test_a_call_without_an_operation_is_one_of_its_own(sink: FakeSink) -> None:
    meter.record_llm(level=None, model="m", usage=None, input_chars=4000, output_chars=400)
    (op,) = sink.settled
    assert op.feature == "other"
    (call,) = op.calls
    assert (call.level, call.input_tokens, call.output_tokens, call.estimated) == ("Medium", 1000, 100, True)


def test_a_refused_operation_does_not_run() -> None:
    meter.set_sink(FakeSink(refuse=True))
    ran = False
    try:
        with pytest.raises(meter.CreditsUsedUp, match="used up"):
            with meter.operation("chat:c:2", "chat.question"):
                ran = True
    finally:
        meter.set_sink(None)
    assert not ran


def test_operations_of_two_threads_stay_apart(sink: FakeSink) -> None:
    def work(key: str) -> None:
        with meter.operation(key, "chat.question"):
            meter.record_llm(level="Low", model="m", usage={"prompt_tokens": 1, "completion_tokens": 1})

    threads = [threading.Thread(target=work, args=(f"chat:{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(len(op.calls) for op in sink.settled) == [1, 1, 1, 1]


def test_a_stream_keeps_the_usage_chunk() -> None:
    chunks = [
        {"model": "m", "choices": [{"delta": {"content": "Hel"}}]},
        {"model": "m", "choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
        {"model": "m", "choices": [], "usage": {"prompt_tokens": 1200, "completion_tokens": 30}},
    ]
    completion = assemble_stream(chunks)
    assert completion.choices[0].message.content == "Hello"
    assert completion.usage == {"prompt_tokens": 1200, "completion_tokens": 30}


# ------------------------------------------------------------------------------------------------------------- sink


class FlakyStore:
    """A ledger in memory that can be made unreachable."""

    def __init__(self, left: Decimal = Decimal("10000")) -> None:
        self.down = False
        self.left = left
        self.settled: list[tuple[OperationRecord, list[CallRecord]]] = []

    def _check(self) -> None:
        if self.down:
            raise ConnectionError("Neon not reachable")

    def ensure_grant(self, account, month, at) -> bool:
        self._check()
        return False

    def settle(self, account, record, calls) -> bool:
        self._check()
        self.settled.append((record, calls))
        return True

    def balance(self, account, month):
        self._check()
        return SimpleNamespace(left=self.left)


def finished(key: str, *calls: meter.MeteredCall, feature: str = "chat.question") -> meter.Operation:
    now = datetime.now(UTC)
    return meter.Operation(key=key, feature=feature, started_at=now, finished_at=now, calls=list(calls))


def test_a_charge_neon_cannot_take_waits_in_memory_and_is_written_later() -> None:
    store = FlakyStore()
    ledger_sink = billing.LedgerSink(store, "plant", replace(CFG, mode="enforce", retry_s=3600))  # type: ignore[arg-type]
    store.down = True
    ledger_sink.settle(finished("chat:a", llm("Medium", 1000, 100)))
    ledger_sink.settle(finished("chat:b", llm("Medium", 1000, 100)))
    assert ledger_sink.pending() == 2 and store.settled == []
    assert ledger_sink.flush() == 0
    store.down = False
    assert ledger_sink.flush() == 2
    assert [r.key for r, _ in store.settled] == ["chat:a", "chat:b"]
    ledger_sink.close()


def test_enforce_refuses_at_zero_and_records_the_refusal_shadow_never_refuses() -> None:
    store = FlakyStore(left=Decimal("0"))
    enforce = billing.LedgerSink(store, "plant", replace(CFG, mode="enforce"))  # type: ignore[arg-type]
    with pytest.raises(meter.CreditsUsedUp):
        enforce.allow(meter.Operation(key="chat:x", feature="chat.question", started_at=datetime.now(UTC)))
    ((record, calls),) = store.settled
    assert record.status == "refused" and record.credits == 0 and calls == []
    assert record.detail["key"] == "chat:x"
    shadow = billing.LedgerSink(store, "plant", replace(CFG, mode="shadow"))  # type: ignore[arg-type]
    shadow.allow(meter.Operation(key="chat:y", feature="chat.question", started_at=datetime.now(UTC)))


def test_the_ledger_being_down_never_refuses_work() -> None:
    store = FlakyStore(left=Decimal("0"))
    store.down = True
    sink_ = billing.LedgerSink(store, "plant", replace(CFG, mode="enforce"))  # type: ignore[arg-type]
    sink_.allow(meter.Operation(key="chat:z", feature="chat.question", started_at=datetime.now(UTC)))


def test_a_settled_charge_lowers_the_cached_balance() -> None:
    store = FlakyStore(left=Decimal("1.00"))
    sink_ = billing.LedgerSink(store, "plant", replace(CFG, mode="enforce"))  # type: ignore[arg-type]
    assert sink_.left() == Decimal("1.00")
    sink_.settle(finished("chat:c", *(llm("Medium", i, o) for i, o in QUESTION)))
    assert sink_.left() == Decimal("-0.08")
    with pytest.raises(meter.CreditsUsedUp):
        sink_.allow(meter.Operation(key="chat:d", feature="chat.question", started_at=datetime.now(UTC)))


# ----------------------------------------------------------------------------------------------- schema (PostgreSQL)


def alembic_config(url: str) -> Config:
    config = Config(str(REPO / "alembic.ini"), ini_section="billing")
    config.set_main_option("sqlalchemy.url", url)
    return config


@pytest.fixture(scope="module")
def pg_server():
    with postgres_server() as url:
        yield url


@pytest.fixture
def ledger_url(pg_server):
    with fresh_database(pg_server) as url:
        command.upgrade(alembic_config(url), "head")
        yield url


@pytest.fixture
def store(ledger_url):
    ledger = BillingStore.from_url(ledger_url)
    yield ledger
    ledger.dispose()


@needs_postgres
def test_the_migration_matches_the_models_and_goes_down_and_up(pg_server) -> None:
    with fresh_database(pg_server) as url:
        config = alembic_config(url)
        command.upgrade(config, "head")
        engine = create_engine(url, poolclass=NullPool)
        try:
            tables = set(inspect(engine).get_table_names(schema=SCHEMA))
            assert tables == {"account", "rate_card", "meter_rate", "operation", "call", "entry", "alembic_version"}
            with engine.connect() as connection:
                context = MigrationContext.configure(
                    connection,
                    opts={
                        "include_schemas": True,
                        "include_name": lambda name, type_, parent: (
                            name == SCHEMA if type_ == "schema" else name != "alembic_version"
                        ),
                    },
                )
                assert compare_metadata(context, BillingBase.metadata) == []
                accounts = connection.execute(text(f"SELECT id, monthly_credits FROM {SCHEMA}.account ORDER BY id"))
                assert [(a, float(c)) for a, c in accounts] == [("demo", 10000.0), ("plant", 10000.0)]
                # Nothing outside the schema.
                others = connection.execute(
                    text(
                        "SELECT count(*) FROM pg_tables "
                        "WHERE schemaname NOT IN ('billing', 'pg_catalog', 'information_schema')"
                    )
                ).scalar()
                assert others == 0
            command.downgrade(config, "base")
            assert set(inspect(engine).get_table_names(schema=SCHEMA)) == {"alembic_version"}
            command.upgrade(config, "head")
        finally:
            engine.dispose()


def operation(
    key: str,
    credits: str,
    *,
    at: datetime,
    feature: str = "chat.question",
    group: str | None = None,
    actor: str = "operator1",
) -> tuple[OperationRecord, list[CallRecord]]:
    record = OperationRecord(
        key=key,
        feature=feature,
        month=billing.month_of(at),
        started_at=at,
        finished_at=at,
        group_id=group,
        actor=actor,
        actor_id=actor,
        level="Medium",
        calls=1,
        credits=Decimal(credits),
        detail={"title": key, "href": "/furnacemind"},
    )
    calls = [
        CallRecord(
            seq=1,
            meter="llm",
            level="Medium",
            credits=Decimal(credits),
            at=at,
            step="Step A",
            model="vendor/secret-model",
            input_tokens=1000,
            output_tokens=100,
        )
    ]
    return record, calls


@needs_postgres
def test_the_journal_grants_once_settles_once_and_cannot_be_changed(store: BillingStore) -> None:
    at = datetime(2026, 12, 16, 6, 0, tzinfo=UTC)
    assert store.ensure_grant("plant", "2026-12", at) is True
    assert store.ensure_grant("plant", "2026-12", at) is False
    record, calls = operation("chat:c1:t1", "1.08", at=at)
    assert store.settle("plant", record, calls) is True
    assert store.settle("plant", record, calls) is False  # a replay writes nothing
    balance = store.balance("plant", "2026-12")
    assert (balance.total, balance.spent, balance.left) == (Decimal("10000.00"), Decimal("1.08"), Decimal("9998.92"))
    assert store.balance("demo", "2026-12").left == 0  # the demo account is apart
    with store.engine.begin() as connection, pytest.raises(DBAPIError, match="written once"):
        connection.execute(text(f"UPDATE {SCHEMA}.entry SET credits = 0"))
    with store.engine.begin() as connection, pytest.raises(DBAPIError, match="written once"):
        connection.execute(text(f"DELETE FROM {SCHEMA}.call"))


@needs_postgres
def test_rate_cards_are_added_only_when_the_rates_change(store: BillingStore) -> None:
    rows = billing.rate_rows(CFG)
    at = datetime(2026, 12, 16, tzinfo=UTC)
    first = store.add_rate_card(billing.rates_hash(rows), rows, effective_from=at)
    assert store.add_rate_card(billing.rates_hash(rows), rows, effective_from=at) == first
    changed = [dict(r) for r in rows]
    changed[0]["per_1k_input"] = Decimal("0.02")
    second = store.add_rate_card(billing.rates_hash(changed), changed, effective_from=at + timedelta(hours=1))
    assert second == first + 1
    card, rates = store.rate_card(at + timedelta(minutes=30))
    assert card.version == first and len(rates) == 4


@needs_postgres
def test_the_views_show_credits_and_never_a_model_name(store: BillingStore, monkeypatch) -> None:
    monkeypatch.setenv("BF_BILLING_MODE", "enforce")
    sink_ = billing.use(store, cfg=replace(CFG, mode="enforce"))
    try:
        sink_.sync_rates()
        with meter.operation(
            "chat:c9:t1",
            "chat.question",
            group_id="c9",
            actor="operator1",
            actor_id="u1",
            detail={"title": "Why did the fuel rate go up?", "href": "/furnacemind?c=c9"},
        ) as op:
            for tokens_in, tokens_out in QUESTION:
                meter.record_llm(
                    level="Medium",
                    model="vendor/secret-model",
                    usage={"prompt_tokens": tokens_in, "completion_tokens": tokens_out},
                )
            meter.record_search("knowledge_docs", tokens=40)
        assert op.credits == pytest.approx(1.18)
        with meter.operation("fmrun:r1", "job.run", group_id="job-1", actor="supervisor1", actor_id="u2"):
            with meter.step("Shift Pulse"):
                meter.record_llm(
                    level="Medium",
                    model="vendor/secret-model",
                    usage={"prompt_tokens": 10500, "completion_tokens": 220},
                )
        assert billing.credits_for(["chat:c9:t1", "fmrun:r1", "nope"]) == {"chat:c9:t1": 1.18, "fmrun:r1": 0.3}
        assert billing.step_credits(["fmrun:r1"]) == {"fmrun:r1": {"Shift Pulse": 0.3}}
        assert billing.group_credits(["job-1"]) == {"job-1": 0.3}

        head = billing.summary()
        assert head.configured and head.total == 10000 and head.used == pytest.approx(1.48)
        admin = billing.credits_view(admin=True)
        assert {u.feature: u.credits for u in admin.by_feature} == {"chat.question": 1.18, "job.run": 0.3}
        assert {p.person for p in admin.by_person or []} == {"operator1", "supervisor1"}
        assert billing.credits_view(admin=False).by_person is None
        mine = billing.operations(actor_id="u1")
        assert [o.key for o in mine.operations] == ["chat:c9:t1"]
        detail = billing.operation_detail("chat:c9:t1")
        assert [i.kind for i in detail.items] == ["AI model call"] * 3 + ["Document search"]
        dumped = detail.model_dump_json() + admin.model_dump_json() + mine.model_dump_json()
        assert "secret-model" not in dumped and "vendor" not in dumped

        billing.set_month_credits(SimpleNamespace(name="admin", role="admin", client_ip=None), 1.48, "Test cap")
        assert billing.summary().status == "used_up"
        with pytest.raises(meter.CreditsUsedUp):
            with meter.operation("chat:c9:t2", "chat.question"):
                pass
        assert [u.refused for u in billing.credits_view(admin=True).by_feature if u.feature == "chat.question"] == [1]
    finally:
        billing.reset()
