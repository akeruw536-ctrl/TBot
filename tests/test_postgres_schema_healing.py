"""Regression test for the 2026-12-28 "martingale not resetting" report,
which turned out to be two separate real bugs discovered while
investigating a Railway log (f431d7c0-logs...): the martingale logic itself
was correct (traced by hand against the account's own trade-table export --
every observed stake value was exactly consistent with the reset-on-win
logic once overlapping, cross-symbol trade durations are accounted for),
but the live process had silently stopped trading on 3 of 5 symbols and
stopped persisting ANY state, with no indication of this other than a wall
of recurring tracebacks.

Root cause #1: `CREATE TABLE IF NOT EXISTS` is a complete no-op whenever a
table of that name already exists -- so whatever columns a table happened
to have the moment it was FIRST created under this DB_SCHEMA are preserved
forever, even as data/schemas.py keeps evolving. In production, the live
`model_versions` table was missing its `symbol` column, so
models/registry.py's `UPDATE model_versions SET is_active = 0 WHERE
symbol = ...` failed with `psycopg.errors.UndefinedColumn: column "symbol"
does not exist` on every (re)training cycle for R_50, R_75 and R_100.

Root cause #2 (the one that turned one bad statement into a permanent
outage): a failed Postgres statement leaves the connection in "current
transaction is aborted" state, and nothing in this project's many
best-effort try/except call sites ever called rollback() to clear it --
so once root cause #1 fired once, EVERY later cycle's storage write (model
registration, runtime-state persistence, and this session's new
save_trade/update_trade_result) failed the exact same way, forever, until
the container was restarted. The log showed this precise pattern straight
through to its last line, ~2 minutes later, with zero recovery.

This file locks in both fixes:
  1. data/storage.py's _ensure_columns_exist() self-heals a table that's
     missing a column data/schemas.py defines, via a best-effort, nullable
     `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` pass run once per connect.
  2. _PgConnectionProxy.execute()/executemany() roll back automatically on
     any failure, so the NEXT call on the same connection starts clean
     instead of inheriting a permanently aborted transaction.

Both are verified directly against a real local Postgres instance (no
mocking psycopg) since the whole point is Postgres-specific transaction
semantics that a SQLite-backed test can't exercise.
"""
from __future__ import annotations

import os

import psycopg
import pytest

from data.storage import connect_configured, _column_definitions
from data.schemas import SCHEMA_STATEMENTS_POSTGRES

pytestmark = pytest.mark.skipif(
    not os.environ.get("TEST_POSTGRES_URL"),
    reason="needs a real local Postgres instance; set TEST_POSTGRES_URL to run this file",
)


@pytest.fixture
def pg_schema():
    """A fresh, uniquely-named schema per test, dropped afterward."""
    schema = "pytest_schema_healing"
    url = os.environ["TEST_POSTGRES_URL"]
    admin = psycopg.connect(url, autocommit=True)
    admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    yield schema, url
    admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    admin.close()


def test_column_definitions_parser_ignores_inline_sql_comments():
    """data/schemas.py documents several columns with trailing
    '-- CALL | PUT | NO_TRADE'-style comments -- an earlier draft of this
    parser mistook comment words for bogus extra columns (e.g. tried to
    ALTER TABLE ... ADD COLUMN "--" CALL). None of that garbage may appear
    in the parsed column list for any table this project defines."""
    for stmt in SCHEMA_STATEMENTS_POSTGRES:
        parsed = _column_definitions(stmt)
        if parsed is None:
            continue
        _table, columns = parsed
        for col, _type in columns:
            assert col != "--", f"a comment was parsed as a column in: {stmt[:80]}"
            assert not col.startswith("--"), f"a comment leaked into a column name: {col!r}"


def test_stale_table_missing_a_column_is_self_healed_on_connect(pg_schema, monkeypatch):
    """Reproduces the exact production incident: a model_versions table
    that exists but predates the `symbol` column data/schemas.py now
    defines. connect_configured() must add the missing column so the
    real query that crashed production (an UPDATE filtering on `symbol`)
    succeeds afterward."""
    schema, url = pg_schema
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("DB_SCHEMA", schema)

    admin = psycopg.connect(url, autocommit=True)
    admin.execute(f'CREATE SCHEMA "{schema}"')
    admin.execute(f'CREATE TABLE "{schema}".model_versions '
                  '(model_id TEXT PRIMARY KEY, horizon_seconds INTEGER NOT NULL, created_epoch REAL)')
    admin.close()

    conn = connect_configured("ignored.sqlite3")
    # This is the literal statement that crashed production (models/registry.py).
    conn.execute("UPDATE model_versions SET is_active = 0 WHERE symbol = ? AND horizon_seconds = ?",
                 ("R_50", 300))
    conn.commit()
    conn.close()


def test_connection_recovers_after_a_failed_statement_instead_of_staying_poisoned(pg_schema, monkeypatch):
    """Before the auto-rollback fix, any failed statement left the shared
    Postgres connection permanently unusable (InFailedSqlTransaction on
    every later call) until the process restarted. A later, unrelated call
    on the SAME connection object must now succeed."""
    schema, url = pg_schema
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("DB_SCHEMA", schema)

    conn = connect_configured("ignored.sqlite3")
    with pytest.raises(Exception):
        conn.execute("SELECT * FROM this_table_does_not_exist")

    # The regression: before the fix, this next, otherwise-valid call would
    # ALSO raise (InFailedSqlTransaction), even though it has nothing to do
    # with the table that doesn't exist.
    row = conn.execute("SELECT 1").fetchone()
    assert row == (1,)
    conn.commit()
    conn.close()
