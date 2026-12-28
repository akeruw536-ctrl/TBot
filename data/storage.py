"""
Thin SQLite storage layer over the schema in data/schemas.py.

Deliberately NOT an ORM -- plain parameterized SQL and pandas round-trips,
so migrating to PostgreSQL/TimescaleDB/DuckDB later is a connection-layer
swap, not a rewrite of every call site.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager

import pandas as pd

from data.schemas import SCHEMA_STATEMENTS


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
