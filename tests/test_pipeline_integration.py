"""
Integration tests for Phase D additions: the single authoritative pipeline's
active-trade blocking, the model registry's versioning discipline, and the
LiveExecution safety gate. These complement (not replace) the look-ahead
suite in test_no_lookahead.py and the risk-manager unit tests in
test_risk_manager.py -- spec section 32's broader test list (data-layer,
MTF-alignment, Monte-Carlo-reproducibility, backtesting-leakage tests) is
still only partially covered; see the final report's "Known Limitations".
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from app.pipeline_backtest import run_pipeline_backtest
from data.storage import connect, init_db
from models.production_model import train_production_model
from models.registry import register_model, get_active_model_id
from execution.adapters import LiveExecution
from app.config import load_config


def test_active_trade_blocking_structurally_prevents_overlap(tmp_path):
    """Spec section 22's bug: a trade must stay 'active' until its duration
    expires, and must block new entries on the same symbol meanwhile. This
    asserts the blocked count is strictly positive on a run that produces
    at least one trade -- the bug this fixes made that count always zero.

    This test (and simulate_ticks-backed tests generally) used to be
    intermittently flaky ACROSS SEPARATE TEST RUNS despite a fixed seed=3:
    root-caused 2026-12-29 to data/historical.py:simulate_ticks() seeding
    its RNG with `hash(symbol)`, and Python randomizes str hashing per
    process (PYTHONHASHSEED) by design -- so "the same seed" was silently
    producing a different synthetic tick series on every fresh interpreter
    launch, including every separate pytest invocation. Fixed by replacing
    hash(symbol) with a real deterministic checksum (zlib.crc32) in that
    function; this test is the regression guard for that fix staying fixed,
    not just for the active-trade-blocking logic it was originally written
    for. See data/historical.py:_stable_symbol_offset's docstring for the
    full incident writeup."""
    summary = run_pipeline_backtest(symbol="R_10", timeframes=["1m"], base_timeframe="1m",
                                     n_ticks=40000, live_split_frac=0.6, seed=3)
    if summary.n_trades > 0:
        assert summary.n_blocked_by_active_trade > 0, (
            "A trade was opened but no subsequent bar was ever blocked by it -- "
            "the active-trade overlap bug may have regressed."
        )
    # Regardless of trade count, no decision should claim to be both an
    # active-trade-block AND a fresh trade in the same record.
    for d in summary.decisions:
        if d.reason_factors.get("active_trade_block"):
            assert d.direction == "NO_TRADE"


def test_model_registry_never_deletes_deactivated_versions(tmp_path):
    db_path = str(tmp_path / "registry.sqlite3")
    init_db(db_path)
    conn = connect(db_path)

    X = np.random.default_rng(0).normal(size=(300, 5))
    y = (X[:, 0] > 0).astype(float)
    cols = [f"f{i}" for i in range(5)]
    pm1 = train_production_model(X, y, cols, "h5", 5, random_state=0)
    register_model(conn, pm1, symbol="R_10")
    assert get_active_model_id(conn, "R_10", 5) == pm1.version_tag

    time.sleep(1.1)   # version tags are timestamp-derived; ensure distinctness
    pm2 = train_production_model(X, y, cols, "h5", 5, random_state=1)
    register_model(conn, pm2, symbol="R_10")

    rows = conn.execute("SELECT model_id, is_active FROM model_versions WHERE symbol='R_10'").fetchall()
    assert len(rows) == 2, "Deploying a new model version must not delete the old row (full provenance history)."
    assert get_active_model_id(conn, "R_10", 5) == pm2.version_tag
    inactive = [r for r in rows if r[0] == pm1.version_tag][0]
    assert inactive[1] == 0, "The superseded model must be marked inactive, not left (falsely) active."
    conn.close()


def test_live_execution_refuses_outside_live_mode():
    cfg = load_config("config.yaml")
    assert cfg.mode != "live"
    with pytest.raises(RuntimeError):
        LiveExecution(client=None, cfg=cfg)


def test_active_trade_settles_across_a_refetched_rolling_window():
    """Regression test for a real live-deployment bug (2026-12-28): two
    real trades (R_25, R_50) sat 'active' for 2+ hours and never settled.
    Root cause: app/live_runner.py re-fetches a fixed-size ROLLING window
    of the most recent candles from Deriv every cycle and passes
    `t = len(window) - 1` into step() -- once the window first fills, that
    index stays roughly constant forever regardless of how much wall-clock
    time passes, so the old `t >= expiry_bar_index` check could never fire
    again. This simulates exactly that: a trade opened against one window,
    then checked again against a completely different, independently-built
    window (same as a fresh Deriv fetch) whose epochs have advanced past
    the trade's expiry -- it must settle on that first later check, not
    stay blocked."""
    from app.config import load_config
    from data.historical import simulate_ticks, build_candles
    from engine.pipeline import build_pipeline_artifacts, step
    from engine.symbol_state import ActiveTrade, SymbolState
    from features.technical import build_all_features
    from models.production_model import train_production_model
    from models.targets import build_labels
    from risk.risk_manager import RiskManager, RiskState

    cfg = load_config("config.yaml")
    symbol = "R_10"

    ticks = simulate_ticks(symbol, 4000 * 30, seed=1)
    candles = {"1m": build_candles(ticks, "1m")}
    base = candles["1m"]
    feats = build_all_features(base)
    labels = build_labels(base, {"h5": 5})
    cols = [c for c in feats.columns if feats[c].dtype.kind in "fc" and c != "epoch"]
    valid = feats.index.intersection(labels.dropna().index)
    model = train_production_model(feats.loc[valid, cols].to_numpy(dtype=float),
                                    labels.loc[valid, "direction_h5"].to_numpy(dtype=float),
                                    cols, "h5", 5)
    assert model is not None

    risk_state = RiskState(session_start_balance=1000.0, current_balance=1000.0)
    risk_mgr = RiskManager(fixed_stake=1.0, max_daily_loss_fraction=0.99,
                            max_consecutive_losses=99, cooldown_seconds=0,
                            max_concurrent_trades_per_symbol=1)
    state = SymbolState(symbol=symbol, candles_by_tf={}, base_timeframe="1m", risk_state=risk_state)

    artifacts = build_pipeline_artifacts(candles, "1m", "h5", 5, model)
    t0 = len(artifacts.merged_feats) - 1
    entry_epoch = float(artifacts.merged_feats["epoch"].iloc[t0])
    bar_secs = 60.0
    state.active_trade = ActiveTrade(symbol=symbol, direction="CALL",
                                      entry_bar_index=t0, expiry_bar_index=t0 + 30,
                                      entry_epoch=entry_epoch, expiry_epoch=entry_epoch + 30 * bar_secs,
                                      stake=1.0)

    # A brand-new, independently-fetched window (different seed = a
    # different object entirely, like a real fresh Deriv response) whose
    # epochs have been shifted to land after the trade's expiry.
    ticks2 = simulate_ticks(symbol, 4000 * 30, seed=999)
    candles2 = {"1m": build_candles(ticks2, "1m")}
    base2 = candles2["1m"].copy()
    shift = (entry_epoch + 35 * bar_secs) - float(base2["epoch"].iloc[-1])
    base2["epoch"] = base2["epoch"] + shift
    base2["time"] = pd.to_datetime(base2["epoch"], unit="s", utc=True)
    candles2["1m"] = base2

    artifacts2 = build_pipeline_artifacts(candles2, "1m", "h5", 5, model)
    t = len(artifacts2.merged_feats) - 1
    close_prices = base2["close"].to_numpy()

    decision, settlement = step(symbol, t, artifacts2, state, risk_mgr, "paper", cfg, close_prices,
                                 model_versions={"ml": model.version_tag}, seed=1)

    assert settlement is not None, (
        "Trade did not settle against a freshly-refetched later window -- "
        "the rolling-window settlement bug may have regressed."
    )
    assert state.active_trade is None, "Settled trade must clear active_trade (symbol must be free to trade again)."
