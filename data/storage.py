"""
Thin SQLite storage layer over the schema in data/schemas.py.

Deliberately NOT an ORM -- plain parameterized SQL and pandas round-trips,
so migrating to PostgreSQL/TimescaleDB/DuckDB later is a connection-layer
swap, not a rewrite of every call site.

Postgres support (connect_configured(), below the SQLite functions) is
exactly that connection-layer swap: when DATABASE_URL is set (Railway +
Supabase/Postgres), every reader/writer function in this module and in
models/registry.py keeps working completely unmodified, because
_PgConnectionProxy/_PgCursorProxy present the same `?`-placeholder,
sqlite3.Connection-shaped interface that those functions were written
against -- translating `?` -> `%s` and the handful of SQLite
`INSERT OR IGNORE`/`INSERT OR REPLACE` statements this project actually
uses into Postgres `ON CONFLICT` equivalents under the hood. If DATABASE_URL
is not set, connect_configured() falls back to the plain SQLite path below,
unchanged.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager

import pandas as pd

from data.schemas import SCHEMA_STATEMENTS, SCHEMA_STATEMENTS_POSTGRES


def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")   # safer under concurrent read/write
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path: str) -> None:
    conn = connect(db_path)
    try:
        for stmt in SCHEMA_STATEMENTS:
            conn.execute(stmt)
        conn.commit()
    finally:
        conn.close()


@contextmanager
def session(db_path: str):
    conn = connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# --------------------------------------------------------------------------
# Postgres support (Railway/Supabase DATABASE_URL + DB_SCHEMA)
# --------------------------------------------------------------------------

# Exact translations for the only SQLite upsert statements this project
# issues (data/storage.py:save_ticks/save_candles/save_features/
# save_model_version, matched by their primary keys in data/schemas.py).
# Kept as an explicit lookup table rather than a general SQL parser: a
# future call site using a NEW "INSERT OR IGNORE/REPLACE" string that isn't
# listed here will simply fail loudly against Postgres (clear syntax
# error) rather than silently doing the wrong thing.
_UPSERT_TRANSLATIONS = {
    "INSERT OR IGNORE INTO raw_ticks (symbol, epoch, price) VALUES (?, ?, ?)":
        "INSERT INTO raw_ticks (symbol, epoch, price) VALUES (%s, %s, %s) "
        "ON CONFLICT (symbol, epoch) DO NOTHING",
    "INSERT OR REPLACE INTO candles (symbol, timeframe, epoch, open, high, low, close) "
    "VALUES (?, ?, ?, ?, ?, ?, ?)":
        "INSERT INTO candles (symbol, timeframe, epoch, open, high, low, close) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s) "
        "ON CONFLICT (symbol, timeframe, epoch) DO UPDATE SET "
        "open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low, close = EXCLUDED.close",
    "INSERT OR REPLACE INTO features (symbol, timeframe, epoch, feature_version, feature_json) "
    "VALUES (?, ?, ?, ?, ?)":
        "INSERT INTO features (symbol, timeframe, epoch, feature_version, feature_json) "
        "VALUES (%s, %s, %s, %s, %s) "
        "ON CONFLICT (symbol, timeframe, epoch, feature_version) DO UPDATE SET "
        "feature_json = EXCLUDED.feature_json",
    "INSERT OR REPLACE INTO runtime_state (key, value_json, updated_epoch) VALUES (?, ?, ?)":
        "INSERT INTO runtime_state (key, value_json, updated_epoch) VALUES (%s, %s, %s) "
        "ON CONFLICT (key) DO UPDATE SET value_json = EXCLUDED.value_json, updated_epoch = EXCLUDED.updated_epoch",
}
# save_model_version builds its INSERT OR REPLACE with an f-string (column
# list comes from a tuple), so it can't be matched by a fixed literal --
# handled separately via _is_model_versions_upsert() below.


def _is_model_versions_upsert(sql: str) -> bool:
    return sql.startswith("INSERT OR REPLACE INTO model_versions (")


def _translate_model_versions_upsert(sql: str) -> str:
    # sql looks like: INSERT OR REPLACE INTO model_versions (col1, col2, ...) VALUES (?, ?, ...)
    inner = sql[len("INSERT OR REPLACE INTO model_versions ("):]
    cols_part, values_part = inner.split(") VALUES (", 1)
    cols = [c.strip() for c in cols_part.split(",")]
    n = len(cols)
    placeholders = ", ".join(["%s"] * n)
    update_cols = [c for c in cols if c != "model_id"]
    update_clause = ", ".join(f"{c} = EXCLUDED.{c}" for c in update_cols)
    return (f"INSERT INTO model_versions ({', '.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT (model_id) DO UPDATE SET {update_clause}")


class _PgCursorProxy:
    """Wraps a psycopg cursor so every existing caller written for
    sqlite3's '?' placeholder style (and the project's few SQLite upsert
    statements) keeps working completely unmodified against Postgres."""

    def __init__(self, cursor):
        self._cursor = cursor

    def _translate(self, sql: str) -> str:
        stripped = sql.strip()
        if stripped in _UPSERT_TRANSLATIONS:
            return _UPSERT_TRANSLATIONS[stripped]
        if _is_model_versions_upsert(stripped):
            return _translate_model_versions_upsert(stripped)
        return sql.replace("?", "%s")

    def execute(self, sql, params=None):
        self._cursor.execute(self._translate(sql), params if params is not None else ())
        return self

    def executemany(self, sql, seq_of_params):
        self._cursor.executemany(self._translate(sql), list(seq_of_params))
        return self

    def fetchone(self):
        return self._cursor.fetchone()

    def fetchall(self):
        return self._cursor.fetchall()

    @property
    def lastrowid(self):
        # psycopg has no .lastrowid (not every table has a RETURNING-able
        # serial id fetched this way); only save_signal()/save_trade() rely
        # on this, and both are rewritten with RETURNING id below in
        # _PgConnectionProxy.
        return getattr(self._cursor, "lastrowid", None)

    @property
    def description(self):
        return self._cursor.description

    def __iter__(self):
        return iter(self._cursor)

    def close(self):
        self._cursor.close()


class _PgConnectionProxy:
    """Duck-types sqlite3.Connection's subset this project actually uses
    (execute/executemany/commit/rollback/close/cursor), so
    connect_configured() can hand back something every existing function in
    this module, models/registry.py, and pandas.read_sql_query all accept
    without modification."""

    def __init__(self, pg_conn):
        self._conn = pg_conn
        self._conn.autocommit = False

    def cursor(self):
        return _PgCursorProxy(self._conn.cursor())

    def execute(self, sql, params=None):
        # AUTO-ROLLBACK (2026-12-28 incident): a failed statement leaves a
        # Postgres connection in "current transaction is aborted" state --
        # every later statement on it fails the same way, forever, until
        # something calls rollback(). Nothing in this project's many
        # best-effort try/except call sites (register_model,
        # _persist_runtime_state, save_trade, ...) ever did that, so a
        # single transient/schema error permanently killed storage for the
        # rest of the process's life (confirmed in production: once
        # register_model() hit a stale table missing a column, EVERY
        # subsequent cycle's writes failed the same way until the container
        # was restarted). Catching here, once, centrally, means every
        # caller's existing try/except-and-log-and-continue pattern
        # actually recovers on the NEXT call instead of staying broken.
        try:
            stripped = sql.strip()
            if (stripped.startswith("INSERT INTO signals (") or stripped.startswith("INSERT INTO trades (")) \
                    and "RETURNING" not in stripped:
                # save_signal()/save_trade() need cur.lastrowid, which psycopg
                # doesn't provide -- append RETURNING id and read it back
                # explicitly.
                cur = self._conn.cursor()
                cur.execute(sql.replace("?", "%s") + " RETURNING id", params if params is not None else ())
                row = cur.fetchone()
                return _LastRowIdCursor(cur, row[0] if row else None)
            cur = self.cursor()
            cur.execute(sql, params)
            return cur
        except Exception:
            self._conn.rollback()
            raise

    def executemany(self, sql, seq_of_params):
        try:
            cur = self.cursor()
            cur.executemany(sql, seq_of_params)
            return cur
        except Exception:
            self._conn.rollback()
            raise

    def commit(self):
        self._conn.commit()

    def rollback(self):
        self._conn.rollback()

    def close(self):
        self._conn.close()


class _LastRowIdCursor:
    def __init__(self, cur, returned_id):
        self._cur = cur
        self.lastrowid = returned_id

    def fetchone(self):
        return self._cur.fetchone()

    def fetchall(self):
        return self._cur.fetchall()

    def close(self):
        self._cur.close()


def _postgres_schema_name() -> str:
    return os.environ.get("DB_SCHEMA", "public")


import re as _re

# Tables/indexes this project's code doesn't actually read or write yet
# (no save_*/load_* function in this module or models/registry.py touches
# them -- they exist in data/schemas.py per the original spec's data model,
# ahead of any code using them). Real incident, 2026-12-28: the account
# owner's DB_SCHEMA was previously used by a DIFFERENT bot (QE) that
# already created its own "trades" table under the same name, without a
# "mode" column -- `CREATE TABLE IF NOT EXISTS trades` is then a no-op
# against that pre-existing, differently-shaped table, and the following
# `CREATE INDEX ... ON trades(symbol, mode)` fails with UndefinedColumn,
# crash-looping the whole worker on every single startup even though this
# engine never actually reads or writes that table. Schema setup below
# treats exactly these non-critical statements as best-effort: log and move
# on if one fails, rather than taking down a process that doesn't need them
# to run. Every OTHER table (raw_ticks, candles, features, model_versions,
# signals, runtime_state) this engine actually depends on still fails loudly
# if its statement doesn't succeed -- a silent partial schema there would be
# a real, hard-to-diagnose correctness bug later.
_NON_CRITICAL_SCHEMA_OBJECTS = {
    "regime_states", "model_predictions", "trades", "monte_carlo_results",
    "idx_predictions_sym_model", "idx_trades_symbol_mode",
}


def _schema_object_name(stmt: str) -> str | None:
    m = _re.search(r"CREATE (?:TABLE|INDEX) IF NOT EXISTS\s+(\w+)", stmt)
    return m.group(1) if m else None


def _column_definitions(create_stmt: str) -> tuple[str, list[tuple[str, str]]] | None:
    """Parses one `CREATE TABLE IF NOT EXISTS <name> (...)` statement (as
    authored in data/schemas.py) into (table_name, [(column, base_type), ...]),
    skipping table-level constructs (FOREIGN KEY, PRIMARY KEY-as-its-own-line,
    etc. -- none currently appear standalone in this project's schema, but
    this stays defensive against one being added later). Used only to drive
    _ensure_columns_exist's best-effort ALTER TABLE ADD COLUMN IF NOT EXISTS
    pass below -- never to create the table itself (CREATE TABLE IF NOT
    EXISTS, above, still does that)."""
    m = _re.match(r"\s*CREATE TABLE IF NOT EXISTS\s+(\w+)\s*\((.*)\)\s*$", create_stmt, _re.DOTALL)
    if not m:
        return None
    table, body = m.group(1), m.group(2)
    # Strip SQL line comments (data/schemas.py documents several columns
    # with trailing "-- CALL | PUT | NO_TRADE"-style comments) BEFORE
    # tokenizing -- otherwise a comment's own words get parsed as a bogus
    # extra "column", since nothing else separates a comment from the real
    # column that follows it on the next line.
    body = "\n".join(line.split("--", 1)[0] for line in body.splitlines())
    # Split on top-level commas only (paren-depth aware) -- a FOREIGN KEY
    # line's own commas/parens (e.g. "FOREIGN KEY (signal_id) REFERENCES
    # signals(id)") must not be split apart.
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(body):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(body[start:i])
            start = i + 1
    parts.append(body[start:])

    columns = []
    for part in parts:
        tokens = part.split()
        if len(tokens) < 2 or tokens[0].upper() in ("FOREIGN", "PRIMARY", "UNIQUE", "CHECK", "CONSTRAINT"):
            continue   # table-level constraint, not a column definition
        columns.append((tokens[0], tokens[1]))   # (column name, base SQL type)
    return table, columns


def _ensure_columns_exist(raw_conn) -> None:
    """Defensive migration, run once per connect: for every table this
    project defines, adds any column missing from the LIVE table, without
    touching existing data, rows, or constraints (a plain nullable `ADD
    COLUMN IF NOT EXISTS`, never re-applying NOT NULL/DEFAULT/PRIMARY KEY).

    Why this exists: `CREATE TABLE IF NOT EXISTS` is a complete no-op
    whenever a table of that name already exists under this DB_SCHEMA --
    whatever columns that table happened to have at the moment it was FIRST
    created (whether from an older version of this project's own schema, or
    a different project sharing the schema, like the 2026-12-28 QE
    collision this module already tolerates for `trades`) are silently kept
    forever, even as data/schemas.py keeps evolving. That exact mismatch
    crashed register_model() in production (2026-12-28):
    `UPDATE model_versions SET is_active = 0 WHERE symbol = ...` failed with
    `psycopg.errors.UndefinedColumn: column "symbol" does not exist` against
    a live `model_versions` table that had been sitting there without it --
    and because nothing rolled back afterward (see _PgConnectionProxy.
    execute's auto-rollback, added in the same fix), every later cycle's
    storage calls kept failing the same way until the container restarted.

    Every ALTER here is independently best-effort: a failure (e.g. a
    same-named column already present with an incompatible type) is logged
    and skipped, never raised -- this only closes gaps that are safe to
    close, on every table this project defines, not just the one that has
    already been observed to need it."""
    import logging
    logger = logging.getLogger("live_runner")
    for stmt in SCHEMA_STATEMENTS_POSTGRES:
        parsed = _column_definitions(stmt)
        if parsed is None:
            continue
        table, columns = parsed
        for col, base_type in columns:
            with raw_conn.cursor() as cur:
                cur.execute("SAVEPOINT ensure_col")
                try:
                    cur.execute(f'ALTER TABLE "{table}" ADD COLUMN IF NOT EXISTS "{col}" {base_type}')
                    cur.execute("RELEASE SAVEPOINT ensure_col")
                except Exception as exc:
                    cur.execute("ROLLBACK TO SAVEPOINT ensure_col")
                    logger.warning("Postgres schema setup: could not ensure column '%s.%s' exists "
                                    "(likely a pre-existing column of an incompatible type) -- "
                                    "continuing. Original error: %s", table, col, exc)


def _connect_postgres(database_url: str):
    import psycopg

    schema = _postgres_schema_name()
    # prepare_threshold=None disables psycopg3's automatic server-side
    # prepared statements (named _pg3_0, _pg3_1, ... after a query repeats a
    # few times). Supabase's pooled connection string (the common default
    # for a serverless/ephemeral host like Railway) goes through PgBouncer
    # in transaction-pooling mode, which hands out the SAME physical
    # backend connection to different client sessions over time -- if one
    # session's "_pg3_0" is still registered on that backend connection
    # when a different session (a fresh container, after a restart or
    # redeploy) tries to prepare its OWN "_pg3_0", Postgres raises
    # DuplicatePreparedStatement, since from its point of view it's the
    # same session reusing a name. This crashed every cold start that
    # happened to land on a backend connection already carrying another
    # session's prepared statements (reproduced in production 2026-12-28:
    # crashed on the first startup attempt, succeeded on Railway's
    # automatic retry a few seconds later purely because that retry
    # happened to get a different/clean pooled connection). Disabling
    # server-side prepare is psycopg3's own documented fix for running
    # behind a transaction-mode pooler -- see
    # https://www.psycopg.org/psycopg3/docs/advanced/prepare.html -- and
    # costs only the (here, negligible) overhead of re-planning each query.
    raw_conn = psycopg.connect(database_url, prepare_threshold=None)
    raw_conn.autocommit = True
    with raw_conn.cursor() as cur:
        cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
    raw_conn.execute(f'SET search_path TO "{schema}"')
    raw_conn.autocommit = False
    for stmt in SCHEMA_STATEMENTS_POSTGRES:
        name = _schema_object_name(stmt)
        critical = name not in _NON_CRITICAL_SCHEMA_OBJECTS
        with raw_conn.cursor() as cur:
            cur.execute("SAVEPOINT schema_stmt")
            try:
                cur.execute(stmt)
                cur.execute("RELEASE SAVEPOINT schema_stmt")
            except Exception as exc:
                cur.execute("ROLLBACK TO SAVEPOINT schema_stmt")
                if critical:
                    raise
                import logging
                logging.getLogger("live_runner").warning(
                    "Postgres schema setup: skipping '%s' (not used by this engine's "
                    "storage functions) -- likely owned by another project sharing this "
                    "DB_SCHEMA ('%s'). Original error: %s", name or stmt[:60], schema, exc,
                )
    _ensure_columns_exist(raw_conn)
    raw_conn.commit()
    return _PgConnectionProxy(raw_conn)


def connect_configured(sqlite_path: str):
    """The entrypoint app/live_runner.py uses instead of connect()+init_db():
    if DATABASE_URL is set (Railway/Supabase Postgres), connects there
    (schema qualified by DB_SCHEMA, default 'public') and returns a
    Postgres-backed connection that behaves like sqlite3.Connection for
    every existing caller. Otherwise falls back to the plain SQLite path,
    unchanged -- exactly today's behavior when DATABASE_URL isn't set.
    """
    database_url = os.environ.get("DATABASE_URL")
    if database_url:
        return _connect_postgres(database_url)
    init_db(sqlite_path)
    return connect(sqlite_path)


# --------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------

def save_ticks(conn: sqlite3.Connection, symbol: str, tick_df: pd.DataFrame) -> int:
    rows = [(symbol, float(e), float(p)) for e, p in zip(tick_df["epoch"], tick_df["price"])]
    conn.executemany(
        "INSERT OR IGNORE INTO raw_ticks (symbol, epoch, price) VALUES (?, ?, ?)", rows
    )
    return len(rows)


def save_candles(conn: sqlite3.Connection, symbol: str, timeframe: str, candle_df: pd.DataFrame) -> int:
    rows = [
        (symbol, timeframe, float(r.epoch), float(r.open), float(r.high), float(r.low), float(r.close))
        for r in candle_df.itertuples()
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO candles (symbol, timeframe, epoch, open, high, low, close) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)", rows
    )
    return len(rows)


def save_features(conn: sqlite3.Connection, symbol: str, timeframe: str,
                   feature_version: str, feature_df: pd.DataFrame, epochs: pd.Series) -> int:
    rows = []
    for epoch, (_, feat_row) in zip(epochs, feature_df.iterrows()):
        rows.append((symbol, timeframe, float(epoch), feature_version,
                     json.dumps(feat_row.dropna().to_dict())))
    conn.executemany(
        "INSERT OR REPLACE INTO features (symbol, timeframe, epoch, feature_version, feature_json) "
        "VALUES (?, ?, ?, ?, ?)", rows
    )
    return len(rows)


def save_model_version(conn: sqlite3.Connection, **fields) -> None:
    cols = ("model_id", "symbol", "horizon_seconds", "algorithm", "feature_version",
            "training_start_epoch", "training_end_epoch", "parameters_json",
            "train_metrics_json", "validation_metrics_json", "test_metrics_json",
            "calibration_metrics_json", "created_epoch", "is_active")
    values = tuple(fields.get(c) for c in cols)
    placeholders = ", ".join("?" for _ in cols)
    conn.execute(
        f"INSERT OR REPLACE INTO model_versions ({', '.join(cols)}) VALUES ({placeholders})",
        values,
    )


def save_signal(conn: sqlite3.Connection, **fields) -> int:
    cols = ("symbol", "epoch", "call_probability", "put_probability", "no_trade_probability",
            "consensus_strength", "regime_compatibility", "entry_quality", "anomaly_flag",
            "decision", "explanation_json")
    values = tuple(fields.get(c) for c in cols)
    placeholders = ", ".join("?" for _ in cols)
    cur = conn.execute(
        f"INSERT INTO signals ({', '.join(cols)}) VALUES ({placeholders})", values
    )
    return cur.lastrowid


def save_trade(conn: sqlite3.Connection, **fields) -> int:
    """Inserts one row into `trades` the moment a trade is actually opened
    (app/live_runner.py, right after a winning decision clears cross-symbol
    arbitration) and returns the new row's id, so the caller can store it on
    the in-memory ActiveTrade (engine/symbol_state.py's trade_row_id) and
    pass it back to update_trade_result() once the trade settles.

    This table previously had NO writer anywhere in the project -- every
    other table (signals, runtime_state, monte_carlo_results, ...) was
    written somewhere, but completed/open trades only ever lived in
    runtime_state's JSON blob (for crash-resume) and in Deriv's own
    reports UI, never queryable from Supabase. That is the specific gap
    this function (and update_trade_result/update_trade_contract_id, below)
    closes."""
    cols = ("symbol", "signal_id", "mode", "direction", "entry_epoch", "entry_price",
            "expiry_seconds", "direction_probability", "entry_quality", "regime_label",
            "monte_carlo_probability", "contract_id")
    values = tuple(fields.get(c) for c in cols)
    placeholders = ", ".join("?" for _ in cols)
    cur = conn.execute(
        f"INSERT INTO trades ({', '.join(cols)}) VALUES ({placeholders})", values
    )
    return cur.lastrowid


def update_trade_contract_id(conn: sqlite3.Connection, trade_id: int, contract_id: str) -> None:
    """Fills in the broker's contract id once a real (demo/live) order is
    accepted -- the trades row is inserted before order submission (so a
    trade is recorded even if submission then fails), so this is always a
    follow-up UPDATE rather than part of the original INSERT."""
    conn.execute("UPDATE trades SET contract_id = ? WHERE id = ?", (contract_id, trade_id))


def update_trade_result(conn: sqlite3.Connection, trade_id: int, exit_epoch: float,
                         exit_price: float, result: str) -> None:
    """Closes out a trades row once engine/pipeline.py:step() reports a
    settlement for it. exit_epoch/exit_price come straight from the same
    close_prices lookup step() already performed to compute won/pnl (see
    its settlement dict), so this never re-derives or approximates them."""
    conn.execute(
        "UPDATE trades SET exit_epoch = ?, exit_price = ?, result = ? WHERE id = ?",
        (exit_epoch, exit_price, result, trade_id),
    )


def save_runtime_state(conn, key: str, value: dict | None) -> None:
    """Upserts one key of the live worker's persisted runtime state (shared
    RiskState under key 'risk_state', each symbol's ActiveTrade-or-None
    under f'active_trade:{symbol}') -- what lets app/live_runner.py resume
    instead of starting blank after a Railway restart/redeploy. value=None
    is stored as SQL NULL (meaning "no active trade"), not omitted, so a
    reload can distinguish "never written" from "explicitly cleared"."""
    conn.execute(
        "INSERT OR REPLACE INTO runtime_state (key, value_json, updated_epoch) VALUES (?, ?, ?)",
        (key, json.dumps(value) if value is not None else None, time.time()),
    )


def load_runtime_state(conn, key: str) -> dict | None:
    row = conn.execute(
        "SELECT value_json FROM runtime_state WHERE key = ?", (key,)
    ).fetchone()
    if row is None or row[0] is None:
        return None
    return json.loads(row[0])


# --------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------

def load_candles(conn: sqlite3.Connection, symbol: str, timeframe: str) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM candles WHERE symbol = ? AND timeframe = ? ORDER BY epoch",
        conn, params=(symbol, timeframe),
    )


def load_ticks(conn: sqlite3.Connection, symbol: str) -> pd.DataFrame:
    df = pd.read_sql_query(
        "SELECT * FROM raw_ticks WHERE symbol = ? ORDER BY epoch", conn, params=(symbol,)
    )
    if not df.empty:
        df["time"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
    return df
