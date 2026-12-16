"""Seed the demo's twin store (user decision 16 Nov 2026, demo branch).

The demo (``python scripts/dev.py --demo``) runs on its own twin store, a SQLite file, so nothing done in a demo
(optimiser runs, accepted plans, yard edits, FurnaceMind conversations) reaches the store the app normally uses. This
script fills it with recent records of the normal store, anonymised on the way (``utils.demo``: plant, site, supplier
and mine names replaced; usernames replaced by ``person`` of ``config/demo.yml``):

* the optimiser runs, their commentaries and plan decisions of the last ``--days`` days (Blend & Fuel Optimiser's
  runs),
* the twin's hourly windows, the shift reports and the shift records of the last ``--report-days`` days (Shift
  reports, Live model tab). A shift whose closing twin window did not evaluate (status other than ``complete``) is left
  out with its report and record, so the demo opens on a shift with its twin values; ``--keep-failed`` keeps them.

The source is read only. FurnaceMind conversations, operator inputs, fact-register versions and the audit log are not
copied: the demo starts with none of them (the yard falls back to the operator-input file, the register to its file).

    python scripts/demo_seed.py                  # into src/storage/demo/twin_demo.sqlite (replaced)
    python scripts/demo_seed.py --days 4 --report-days 10 [--keep-failed]
    python scripts/demo_seed.py --upgrade        # add the tables of a later release, keep the records

A store seeded before a release that added tables (twin_0010: the scheduled FurnaceMind tasks; twin_0011: the
skills; twin_0012: the preferences) or changed one (twin_0011: a job's skills, a run's partial state; twin_0012: the
feedback's AI check) is brought up to date by ``upgrade``
(``scripts/dev.py --demo`` runs it at every start): the missing tables are created empty, a table whose definition
changed is rebuilt with its rows (``CARRY`` fills a new column from the old ones), and the store is stamped at the
head; what the demo holds stays.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DEMO_DB = ROOT / "src" / "storage" / "demo" / "twin_demo.sqlite"
DEMO_URL = f"sqlite:///{DEMO_DB.as_posix()}"

#: Table, time column, which window (``days`` / ``report_days``), username columns.
TABLES: list[tuple[str, str, str, tuple[str, ...]]] = [
    ("snapshot", "window_end", "report_days", ()),
    ("optimiser_run", "finished_at", "days", ("requested_by",)),
    ("optimiser_commentary", "generated_at", "days", ("requested_by",)),
    ("plan_decision", "decided_at", "days", ("decided_by",)),
    ("shift_report", "generated_at", "report_days", ("requested_by",)),
    ("shift_record", "shift_end", "report_days", ()),
]


def head_revision() -> str:
    """The twin schema's head migration (``alembic/twin/versions``): the revision no other names as its parent."""
    import re

    revisions, parents = set(), set()
    for path in (ROOT / "alembic" / "twin" / "versions").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        revisions.update(re.findall(r'^revision\s*=\s*"([^"]+)"', text, re.M))
        parents.update(re.findall(r'^down_revision\s*=\s*"([^"]+)"', text, re.M))
    (head,) = revisions - parents
    return head


def _source_url() -> str:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    url = os.environ.get("BF_TWIN_DB_URL") or os.environ.get("DATABASE_URL") or ""
    if not url or url == "off" or url.startswith("sqlite"):
        sys.exit("No source twin store: set BF_TWIN_DB_URL (or DATABASE_URL) to the store the app normally uses.")
    return url


def _naive(at: Any) -> Any:
    """A timestamp as naive UTC, so PostgreSQL's aware and SQLite's naive values compare."""
    if isinstance(at, datetime) and at.tzinfo is not None:
        return at.astimezone(UTC).replace(tzinfo=None)
    return at


def _clean(row: dict[str, Any], people: tuple[str, ...]) -> dict[str, Any]:
    from utils import demo

    out: dict[str, Any] = {}
    for key, value in row.items():
        if key in people:
            out[key] = demo.person(value)
        elif key == "job_id":
            out[key] = None  # the job records stay behind
        elif isinstance(value, (str, dict, list)):
            out[key] = demo.redact(value)
        else:
            out[key] = value
    return out


def seed(
    source_url: str,
    target_url: str = DEMO_URL,
    *,
    days: int = 4,
    report_days: int = 10,
    keep_failed: bool = False,
) -> dict[str, int]:
    """Copy the recent records of ``source_url`` into a fresh store at ``target_url``; rows copied per table."""
    from sqlalchemy import select

    from data.twin.engine import build_engine
    from data.twin.models import TwinBase

    source = build_engine(source_url, application_name="demo_seed")
    target = build_engine(target_url)
    TwinBase.metadata.drop_all(target)
    TwinBase.metadata.create_all(target)
    with target.begin() as con:
        _stamp_head(con)
    tables = {t.name: t for t in TwinBase.metadata.sorted_tables}
    now = datetime.now(UTC)
    windows = {"days": now - timedelta(days=days), "report_days": now - timedelta(days=report_days)}
    copied: dict[str, int] = {}
    run_ids: set[Any] = set()
    clean_ends: set[Any] = set()  # window ends of the twin windows that evaluated
    with source.connect() as src, target.begin() as dst:
        for name, time_col, window, people in TABLES:
            table = tables[name]
            rows = [dict(r) for r in src.execute(select(table).where(table.c[time_col] >= windows[window])).mappings()]
            if name in ("optimiser_commentary", "plan_decision"):
                rows = [r for r in rows if r["run_id"] in run_ids]
            if name == "snapshot":
                clean_ends = {_naive(r["window_end"]) for r in rows if r.get("status") == "complete"}
                if not keep_failed:
                    rows = [r for r in rows if r.get("status") == "complete"]
            if name in ("shift_report", "shift_record") and not keep_failed:
                rows = [r for r in rows if _naive(r["shift_end"]) in clean_ends]
            if name == "shift_record":
                for r in rows:
                    if r.get("plan_run_id") not in run_ids:
                        r["plan_run_id"] = None
            clean = [_clean(r, people) for r in rows]
            if clean:
                dst.execute(table.insert(), clean)
            if name == "optimiser_run":
                run_ids = {r["id"] for r in rows}
            copied[name] = len(clean)
    source.dispose()
    target.dispose()
    return copied


def _stamp_head(con: Any) -> None:
    """Stamp the store at the head migration, as `alembic -n twin upgrade head` would leave it."""
    from sqlalchemy import text

    con.execute(text("DROP TABLE IF EXISTS alembic_version"))
    con.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL PRIMARY KEY)"))
    con.execute(text("INSERT INTO alembic_version (version_num) VALUES (:v)"), {"v": head_revision()})


#: Values of a column a rebuilt table gains, as SQL over the old table's columns (SQLite), per table and column.
CARRY: dict[str, dict[str, str]] = {
    # twin_0011: a task's one quick skill becomes the first (and only) skill of the job.
    "fm_task": {
        "skills": "CASE WHEN skill IS NULL OR skill = '' THEN '[]' "
        "ELSE json_array(json_object('slug', skill, 'version', NULL)) END",
    },
}


def _create_sql(table: Any, dialect: Any) -> str:
    """``table``'s CREATE TABLE as the model writes it on SQLite (no ``twin`` schema), whitespace folded."""
    import re

    from sqlalchemy.schema import CreateTable

    sql = str(CreateTable(table).compile(dialect=dialect))
    sql = re.sub(r'(TABLE|REFERENCES) (?:"twin"|twin)\.', r"\1 ", sql)  # SQLite has no ``twin`` schema
    return re.sub(r"\s+", " ", sql).strip().rstrip(";")


def _rebuild(con: Any, table: Any) -> None:
    """Rebuild ``table`` from the model: the rows of the columns both have are copied, ``CARRY`` fills new ones, the
    columns the model dropped go."""
    from sqlalchemy import inspect, text

    old = f"{table.name}__before_upgrade"
    before = {c["name"] for c in inspect(con).get_columns(table.name)}
    for (index,) in con.execute(
        text("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = :t AND sql IS NOT NULL"),
        {"t": table.name},
    ).all():
        con.execute(text(f'DROP INDEX "{index}"'))  # index names are global in SQLite: the new table reuses them
    con.execute(text(f'ALTER TABLE "{table.name}" RENAME TO "{old}"'))
    table.create(con)
    carry = {k: v for k, v in CARRY.get(table.name, {}).items() if k not in before}
    columns = [c.name for c in table.columns if c.name in before or c.name in carry]
    values = [carry.get(name, f'"{name}"') for name in columns]
    names = ", ".join(f'"{n}"' for n in columns)
    con.execute(text(f'INSERT INTO "{table.name}" ({names}) SELECT {", ".join(values)} FROM "{old}"'))
    con.execute(text(f'DROP TABLE "{old}"'))


def upgrade(target_url: str = DEMO_URL) -> list[str]:
    """Bring the store at ``target_url`` to the code's tables and stamp it at the head; the records stay. A table the
    store lacks is created; a table whose definition differs (a column or a check added, dropped or changed) is
    rebuilt with its rows. Returns the tables created or rebuilt (none when the store is current)."""
    from sqlalchemy import inspect, text

    from data.twin.engine import build_engine
    from data.twin.models import TwinBase

    target = build_engine(target_url)
    try:
        present = set(inspect(target).get_table_names())
        changed: list[str] = []
        with target.begin() as con:
            # A renamed table keeps the references of the others pointing at its name (the rebuilt table).
            con.execute(text("PRAGMA legacy_alter_table = ON"))
            stored = dict(con.execute(text("SELECT name, sql FROM sqlite_master WHERE type = 'table'")).all())
            for table in TwinBase.metadata.sorted_tables:
                if table.name not in present:
                    table.create(con)
                    changed.append(table.name)
                elif _create_sql(table, con.dialect) != _create_sql_text(stored.get(table.name) or ""):
                    _rebuild(con, table)
                    changed.append(table.name)
            if changed:
                _stamp_head(con)
        return changed
    finally:
        target.dispose()


def _create_sql_text(sql: str) -> str:
    """A stored CREATE TABLE with whitespace folded (as ``_create_sql``)."""
    import re

    return re.sub(r"\s+", " ", sql).strip().rstrip(";")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--days", type=int, default=4, help="twin windows and optimiser runs of the last N days")
    parser.add_argument(
        "--report-days", type=int, default=10, help="twin windows, shift reports and records of the last N days"
    )
    parser.add_argument(
        "--keep-failed", action="store_true", help="keep the shifts whose closing twin window did not evaluate"
    )
    parser.add_argument(
        "--upgrade", action="store_true", help="add the tables of a later release to the demo store, keep its records"
    )
    args = parser.parse_args(argv)
    if args.upgrade:
        if not DEMO_DB.is_file():
            sys.exit(f"no demo store at {DEMO_DB}: seed it first")
        print("tables created or rebuilt:", ", ".join(upgrade()) or "none (the store is current)")
        return 0
    DEMO_DB.parent.mkdir(parents=True, exist_ok=True)
    copied = seed(_source_url(), days=args.days, report_days=args.report_days, keep_failed=args.keep_failed)
    for name, n in copied.items():
        print(f"{name:22} {n:5} rows")
    print(f"demo twin store: {DEMO_DB}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
