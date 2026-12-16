"""Alembic environment of the ``billing`` schema (the credits ledger, Neon only).

    alembic -n billing upgrade head
    alembic -n billing current
    alembic -n billing -x url=postgresql://... upgrade head

Database URL: ``-x url=``, else the section's ``sqlalchemy.url``, else ``BF_BILLING_DB_URL``. The schema is created
here, before Alembic writes its version table ``billing.alembic_version``. Only objects of the ``billing`` schema are
compared by ``--autogenerate``; nothing outside it is touched.
"""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool, text

from data.billing.engine import resolve_billing_url
from data.billing.models import SCHEMA, BillingBase

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = BillingBase.metadata
VERSION_TABLE = "alembic_version"


def database_url() -> str:
    url = context.get_x_argument(as_dictionary=True).get("url") or config.get_main_option("sqlalchemy.url")
    resolved = resolve_billing_url(url or None)
    if not resolved:
        raise SystemExit("No database URL: pass -x url=..., or set BF_BILLING_DB_URL.")
    return resolved


def include_name(name: str | None, type_: str, parent_names: dict[str, str | None]) -> bool:
    """Compare only the billing schema, and not Alembic's own version table."""
    if type_ == "schema":
        return name == SCHEMA
    if type_ == "table":
        return name != VERSION_TABLE
    return True


def _configure(**options: object) -> None:
    context.configure(
        target_metadata=target_metadata,
        version_table=VERSION_TABLE,
        version_table_schema=SCHEMA,
        include_schemas=True,
        include_name=include_name,
        compare_type=True,
        **options,
    )


def run_migrations_offline() -> None:
    """Write the SQL script (``--sql``) instead of running it."""
    _configure(url=database_url(), literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        connection.execute(text(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}"))
        connection.commit()
        _configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
