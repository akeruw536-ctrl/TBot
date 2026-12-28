"""Regression test for the 2026-12-28 "trades table always empty" incident.

Every other table this project writes to (signals, runtime_state,
monte_carlo_results, model_versions, ...) had a writer somewhere in
app/live_runner.py -- `trades` never did. Completed trades only ever lived
in runtime_state's JSON blob (for crash-resume) and in Deriv's own reports
UI; nothing ever queried that count told the trades table what happened.
That meant Supabase's `trades` table showed "0 records" no matter how many
trades actually executed and settled.

This locks in the fix: data/storage.py's save_trade/update_trade_contract_id/
update_trade_result round-trip a trade's full lifecycle (open -> contract_id
assigned -> settled), and engine/pipeline.py's settlement dict now carries
enough information (trade_row_id, entry_price, exit_price, expiry_epoch) for
app/live_runner.py to close out that exact row without re-deriving anything
from close_prices itself.

Runs entirely against the SQLite path (data.storage.connect/init_db) so it
needs no Postgres/Supabase connection to pass in CI; the Postgres code path
(_PgConnectionProxy's RETURNING-id rewrite for "INSERT INTO trades (") was
separately verified directly against a real local Postgres instance during
development of this fix.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.storage import connect, init_db, save_trade, update_trade_contract_id, update_trade_result
from decision.trade_decision import CALL, PUT, NO_TRADE
from engine.pipeline import step, PipelineArtifacts
from engine.symbol_state import ActiveTrade, SymbolState
from risk.risk_manager import RiskManager, RiskState


def test_save_trade_returns_an_id_and_round_trips_full_lifecycle(tmp_path):
    db_path = str(tmp_path / "test.sqlite3")
    init_db(db_path)
    conn = connect(db_path)

    trade_id = save_trade(conn, symbol="R_50", signal_id=None, mode="demo", direction=CALL,
                            entry_epoch=1000.0, entry_price=100.0, expiry_seconds=300,
                            direction_probability=0.6, entry_quality=0.7, regime_label="TREND_UP",
                            monte_carlo_probability=0.58, contract_id=None)
    conn.commit()
    assert isinstance(trade_id, int)

    row = conn.execute("SELECT mode, direction, contract_id, result FROM trades WHERE id = ?",
                        (trade_id,)).fetchone()
    assert row == ("demo", CALL, None, None)   # open, no contract id yet, unsettled

    update_trade_contract_id(conn, trade_id, "C12345")
    conn.commit()
    row = conn.execute("SELECT contract_id FROM trades WHERE id = ?", (trade_id,)).fetchone()
    assert row == ("C12345",)

    update_trade_result(conn, trade_id, exit_epoch=1300.0, exit_price=101.5, result="WIN")
    conn.commit()
    row = conn.execute("SELECT exit_epoch, exit_price, result FROM trades WHERE id = ?",
                        (trade_id,)).fetchone()
    assert row == (1300.0, 101.5, "WIN")


def test_active_trade_defaults_trade_row_id_to_none_for_backward_compatibility():
    """A persisted ActiveTrade saved before trade_row_id existed must still
    load without a TypeError (app/live_runner.py's resume-from-storage path
    relies on this)."""
    legacy_shape = {"symbol": "R_10", "direction": CALL, "entry_bar_index": 5,
                     "expiry_bar_index": 10, "entry_epoch": 100.0, "expiry_epoch": 400.0,
                     "stake": 1.0}
    trade = ActiveTrade(**legacy_shape)
    assert trade.trade_row_id is None


def test_settlement_dict_carries_everything_live_runner_needs_to_close_the_row():
    """engine/pipeline.py:step()'s settlement dict must carry trade_row_id,
    entry_price, exit_price and expiry_epoch -- without these,
    app/live_runner.py has no way to call update_trade_result() with
    accurate values (it would otherwise have to approximate exit_price from
    "whatever the latest close happens to be," which is NOT necessarily the
    bar the trade actually settled on)."""
    n = 50
    epochs = 1_000_000.0 + np.arange(n) * 60.0
    close = 100.0 + np.cumsum(np.random.default_rng(1).normal(0, 0.1, n))
    merged_feats = pd.DataFrame({"epoch": epochs, "atr_pct_14": 0.001})

    class _Artifacts:
        pass

    artifacts = _Artifacts()
    artifacts.merged_feats = merged_feats

    state = SymbolState(symbol="R_10", candles_by_tf={}, base_timeframe="1m")
    # A trade entered at bar 5, already due to settle by bar 10 (expiry_epoch
    # at epochs[10]) -- entry_bar_index/expiry_bar_index are debug-only, per
    # engine/symbol_state.py's module docstring; settlement is epoch-driven.
    state.active_trade = ActiveTrade(symbol="R_10", direction=CALL, entry_bar_index=5,
                                       expiry_bar_index=10, entry_epoch=float(epochs[5]),
                                       expiry_epoch=float(epochs[10]), stake=1.0,
                                       trade_row_id=42)
    state.risk_state = RiskState(session_start_balance=1000.0, current_balance=1000.0)
    risk_mgr = RiskManager(fixed_stake=1.0, max_daily_loss_fraction=0.99,
                            max_consecutive_losses=99, cooldown_seconds=0,
                            max_concurrent_trades_per_symbol=1)

    class _Cfg:
        class monte_carlo:
            min_prob_to_trade = 0.99   # never clears -- this test only cares about settlement
            plateau_tolerance = 0.01
            candidate_horizons_bars = [5]
            n_sims = 100
            block_size = 5
        class decision:
            min_consensus = 0.0
            max_anomaly_score = 1.0
            min_entry_quality = 0.0
            max_obstacle_risk = 1.0
            max_uncertainty_normalized = 1.0

    import engine.pipeline as pipeline_mod
    artifacts.fusion = pd.DataFrame({"fusion_direction": [NO_TRADE] * n})
    artifacts.regimes = pd.DataFrame({"regime_label": ["TREND_UP"] * n,
                                       "regime_confidence": [0.5] * n})
    artifacts.evidence_sources = {}
    artifacts.anomaly = pd.DataFrame({"anomaly_score": [0.0] * n})
    artifacts.obstacles = pd.DataFrame({"obstacle_distance_call_atr": [np.nan] * n,
                                         "obstacle_distance_put_atr": [np.nan] * n})

    decision, settlement = step("R_10", 10, artifacts, state, risk_mgr, "paper", _Cfg(),
                                  close, model_versions={}, seed=1)

    assert settlement is not None, "trade should have settled at bar 10 (its expiry epoch)"
    for key in ("won", "pnl", "entry_price", "exit_price", "trade_row_id", "expiry_epoch"):
        assert key in settlement, f"settlement dict is missing '{key}'"
    assert settlement["trade_row_id"] == 42
    assert settlement["entry_price"] == pytest.approx(float(close[5]))
    assert settlement["exit_price"] == pytest.approx(float(close[10]))
    assert settlement["expiry_epoch"] == pytest.approx(float(epochs[10]))
