"""Connection to the ``billing`` schema (Neon only, user decision 16 Dec 2026).

URL: ``BF_BILLING_DB_URL``; ``off`` (or unset) disables the credits ledger. No fallback to another database and no
SQLite: the ledger is kept in PostgreSQL only.
"""

from __future__ import annotations

import os

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

URL_ENV = "BF_BILLING_DB_URL"
OFF = frozenset({"", "off", "none", "0", "false"})


def resolve_billing_url(url: str | None = None) -> str | None:
    """The explicit URL, else ``BF_BILLING_DB_URL``; None when unset or ``off``. Raises on a URL that is not
    PostgreSQL."""
    value = (url or os.environ.get(URL_ENV) or "").strip()
    if value.lower() in OFF:
        return None
    if value.startswith("postgres://"):
        value = "postgresql://" + value.removeprefix("postgres://")
    if not value.startswith("postgresql"):
        raise ValueError(f"{URL_ENV} must be a PostgreSQL URL (the credits ledger is kept in Neon only)")
    return value


def build_engine(url: str, *, application_name: str = "billing") -> Engine:
    """Pooled engine (pre-ping, 10 s connect timeout, recycled after 30 min: Neon suspends idle computes)."""
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_size=3,
        max_overflow=3,
        pool_recycle=1800,
        connect_args={"connect_timeout": 10, "application_name": application_name},
    )


def session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False, autoflush=False)
