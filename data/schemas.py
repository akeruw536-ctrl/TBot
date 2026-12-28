"""
Database schema (SQLite for the initial local implementation, per spec
section 36). Deliberately plain, portable SQL -- standard types, no
SQLite-specific extensions -- so this can migrate to PostgreSQL/TimescaleDB/
DuckDB later without a rewrite, only a connection-string change plus maybe
swapping INTEGER PRIMARY KEY AUTOINCREMENT for a SERIAL/IDENTITY column.

Timestamps are stored as REAL unix epoch seconds everywhere (not TEXT dates)
so every table sorts and ranges cheaply and consistently; "time" display
columns are reconstructable with to_datetime(epoch, unit="s") in pandas.

Postgres support (added so Railway deployments can use the Supabase/Postgres
DATABASE_URL instead of SQLite on Railway's ephemeral container filesystem,
which loses every row -- model registry, decision history, in-flight trade/
risk state -- on every redeploy or restart): SCHEMA_STATEMENTS_POSTGRES below
is the same tables with `INTEGER PRIMARY KEY AUTOINCREMENT` swapped for
`SERIAL PRIMARY KEY`, which was the only SQLite-specific construct in here.
See data/storage.py:connect_configured() for which one gets used.
"""

from __future__ import annotations

SCHEMA_STATEMENTS = [
    # Raw ticks per symbol. This is the ground truth everything else derives
    # from; candles/features are always re-derivable from this table alone.
    """
    CREATE TABLE IF NOT EXISTS raw_ticks (
        symbol      TEXT    NOT NULL,
        epoch       REAL    NOT NULL,
        price       REAL    NOT NULL,
        PRIMARY KEY (symbol, epoch)
    )
    """,

    # OHLC candles per symbol/timeframe, derived from raw_ticks via
    # data/historical.py:build_candles. Stored so repeated feature/model runs
    # don't re-resample from ticks every time.
    """
    CREATE TABLE IF NOT EXISTS candles (
        symbol      TEXT    NOT NULL,
        timeframe   TEXT    NOT NULL,
        epoch       REAL    NOT NULL,
        open        REAL    NOT NULL,
        high        REAL    NOT NULL,
        low         REAL    NOT NULL,
        close       REAL    NOT NULL,
        PRIMARY KEY (symbol, timeframe, epoch)
    )
    """,

    # Engineered feature vectors, one row per (symbol, timeframe, epoch).
    # feature_json holds the full feature dict -- a wide, ever-growing set of
    # named features is a worse fit for a rigid column schema than for a
    # versioned JSON blob keyed by feature_version (see model_versions).
    """
    CREATE TABLE IF NOT EXISTS features (
        symbol          TEXT    NOT NULL,
        timeframe       TEXT    NOT NULL,
        epoch           REAL    NOT NULL,
        feature_version TEXT    NOT NULL,
        feature_json    TEXT    NOT NULL,
        PRIMARY KEY (symbol, timeframe, epoch, feature_version)
    )
    """,

    # Regime classifier output: probabilistic labels per (symbol, timeframe,
    # epoch), per spec section 10 ("assign probabilities rather than only
    # hard labels"). regime_probs_json = {"TREND_UP": 0.71, "RANGE": 0.12, ...}
    """
    CREATE TABLE IF NOT EXISTS regime_states (
        symbol              TEXT    NOT NULL,
        timeframe           TEXT    NOT NULL,
        epoch               REAL    NOT NULL,
        regime_label        TEXT    NOT NULL,
        regime_probs_json   TEXT    NOT NULL,
        model_id            TEXT    NOT NULL,
        PRIMARY KEY (symbol, timeframe, epoch, model_id)
    )
    """,

    # Every model's raw prediction, independent of whether it was ever acted
    # on -- this is what calibration monitoring (section 33) is computed from.
    """
    CREATE TABLE IF NOT EXISTS model_predictions (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol          TEXT    NOT NULL,
        timeframe       TEXT    NOT NULL,
        epoch           REAL    NOT NULL,
        model_id        TEXT    NOT NULL,
        horizon_seconds INTEGER NOT NULL,
        direction       TEXT    NOT NULL,   -- UP | DOWN | NEUTRAL
        probability     REAL    NOT NULL,
        outcome_known   INTEGER NOT NULL DEFAULT 0,
        outcome_correct INTEGER,            -- NULL until resolved
        resolved_epoch  REAL
    )
    """,

    # Fused, post-decision signals (output of signal/fusion.py), one row per
    # decision point evaluated -- including NO_TRADE decisions, which must be
    # tracked as a first-class outcome per spec section 3.
    """
    CREATE TABLE IF NOT EXISTS signals (
        id                      INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol                  TEXT    NOT NULL,
        epoch                   REAL    NOT NULL,
        call_probability        REAL    NOT NULL,
        put_probability         REAL    NOT NULL,
        no_trade_probability    REAL    NOT NULL,
        consensus_strength      TEXT    NOT NULL,
        regime_compatibility    REAL,
        entry_quality           REAL,
        anomaly_flag            INTEGER NOT NULL DEFAULT 0,
        decision                TEXT    NOT NULL,   -- CALL | PUT | NO_TRADE
        explanation_json        TEXT
    )
    """,

    # Trade objects per spec section 27 -- only created for decision=TRADE
    # signals that also pass risk checks. mode distinguishes research replay
    # vs paper vs demo vs live, per section 45.
    """
    CREATE TABLE IF NOT EXISTS trades (
        id                      INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol                  TEXT    NOT NULL,
        signal_id               INTEGER,
        mode                    TEXT    NOT NULL,   -- paper | demo | live
        direction               TEXT    NOT NULL,
        entry_epoch             REAL    NOT NULL,
        entry_price             REAL    NOT NULL,
        expiry_seconds          INTEGER NOT NULL,
        direction_probability   REAL,
        entry_quality           REAL,
        regime_label            TEXT,
        monte_carlo_probability REAL,
        contract_id             TEXT,               -- Deriv contract id, demo/live only
        exit_epoch              REAL,
        exit_price              REAL,
        result                  TEXT,               -- WIN | LOSS | NULL (open)
        FOREIGN KEY (signal_id) REFERENCES signals(id)
    )
    """,

    # Monte Carlo expiry-selection results, kept for audit/explainability
    # (section 40) and so expiry robustness can itself be backtested later.
    """
    CREATE TABLE IF NOT EXISTS monte_carlo_results (
        id                          INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol                      TEXT    NOT NULL,
        epoch                       REAL    NOT NULL,
        candidate_expiry_seconds    INTEGER NOT NULL,
        direction_success_prob      REAL    NOT NULL,
        median_future_return        REAL,
        p5                          REAL,
        p25                         REAL,
        p50                         REAL,
        p75                         REAL,
        p95                         REAL,
        max_adverse_excursion       REAL,
        max_favorable_excursion     REAL,
        n_simulations               INTEGER NOT NULL
    )
    """,

    # Model registry per spec section 39 -- never silently replace a
    # production model; every version is recorded with its full provenance.
    """
    CREATE TABLE IF NOT EXISTS model_versions (
        model_id            TEXT    PRIMARY KEY,
        symbol               TEXT    NOT NULL,
        horizon_seconds       INTEGER NOT NULL,
        algorithm             TEXT    NOT NULL,
        feature_version       TEXT    NOT NULL,
        training_start_epoch  REAL    NOT NULL,
        training_end_epoch    REAL    NOT NULL,
        parameters_json        TEXT,
        train_metrics_json      TEXT,
        validation_metrics_json TEXT,
        test_metrics_json       TEXT,
        calibration_metrics_json TEXT,
        created_epoch           REAL    NOT NULL,
        is_active               INTEGER NOT NULL DEFAULT 0
    )
    """,

    # Generic key/value runtime-state table (added for Railway/Postgres
    # persistence): survives restarts/redeploys so the live worker can
    # "pick up from where it left off" -- the shared RiskState (daily P&L,
    # consecutive-loss counter, Martingale streak) and each symbol's
    # in-flight ActiveTrade (if any) are written here after every cycle and
    # reloaded at startup, instead of silently resetting to a blank slate
    # every time the container restarts. value_json is a plain JSON blob;
    # no fixed columns, since what's stored here is two different shapes
    # (one RiskState, many per-symbol ActiveTrade-or-null).
    """
    CREATE TABLE IF NOT EXISTS runtime_state (
        key             TEXT    PRIMARY KEY,
        value_json      TEXT,
        updated_epoch   REAL    NOT NULL
    )
    """,

    """CREATE INDEX IF NOT EXISTS idx_candles_sym_tf_epoch ON candles(symbol, timeframe, epoch)""",
    """CREATE INDEX IF NOT EXISTS idx_predictions_sym_model ON model_predictions(symbol, model_id)""",
    """CREATE INDEX IF NOT EXISTS idx_trades_symbol_mode ON trades(symbol, mode)""",
]

# Postgres variant of the same schema. The ONLY SQLite-specific construct
# anywhere above is `INTEGER PRIMARY KEY AUTOINCREMENT` (model_predictions,
# signals, trades, monte_carlo_results); every other type (TEXT, REAL,
# INTEGER) and `CREATE INDEX IF NOT EXISTS` are valid, identical Postgres
# syntax, so this is generated mechanically rather than hand-duplicated --
# keeps the two schemas from silently drifting apart.
SCHEMA_STATEMENTS_POSTGRES = [
    stmt.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
    for stmt in SCHEMA_STATEMENTS
]
