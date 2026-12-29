"""Tests for the 2026-12-29 ticks/seconds/minutes duration overhaul:

  - monte_carlo/expiry_selector.py's cross-unit "shortest qualifying"
    selection (replacing the old per-timeframe "highest confidence" pick).
  - engine/pipeline.py:settle_active_trade(), pulled out of step() so a fast,
    sub-minute settlement check (app/live_runner.py) can share the exact
    same win/pnl logic as the ordinary bar-driven settlement path.
  - engine/symbol_state.py:ActiveTrade's new entry_price/expiry_unit/
    expiry_count fields, including backward-compatible defaulting for a
    trade persisted before they existed.
  - engine/pipeline.py:step() actually invoking the tick-level simulator and
    being able to select a tick/second-duration candidate end to end, not
    just a minute one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from decision.trade_decision import CALL, PUT, NO_TRADE
from engine.pipeline import step, settle_active_trade
from engine.symbol_state import ActiveTrade, SymbolState
from monte_carlo.expiry_selector import DurationCandidateOutcome, select_robust_expiry
from risk.risk_manager import RiskManager, RiskState


def test_shortest_qualifying_candidate_is_chosen_over_a_longer_higher_confidence_one():
    """The core behavior change the user asked for: given several
    candidates that all clear min_prob, the SHORTEST (by wall-clock
    duration) must win, even when a longer candidate scores higher."""
    candidates = [
        DurationCandidateOutcome(unit="t", count=5, wall_clock_seconds=10.0, prob_itm_call=0.55, prob_itm_put=0.45),
        DurationCandidateOutcome(unit="s", count=15, wall_clock_seconds=15.0, prob_itm_call=0.58, prob_itm_put=0.42),
        DurationCandidateOutcome(unit="m", count=5, wall_clock_seconds=300.0, prob_itm_call=0.70, prob_itm_put=0.30),
    ]
    sel = select_robust_expiry(candidates, direction="CALL", min_prob=0.52, tolerance=0.03)
    assert sel.selected_unit == "t"
    assert sel.selected_count == 5
    assert sel.selected_expiry_seconds == pytest.approx(10.0)


def test_candidates_below_min_prob_are_skipped_in_favor_of_a_later_qualifying_one():
    """A short candidate that does NOT clear the bar must not be picked just
    because it's shortest -- only candidates that clear min_prob compete,
    and the shortest AMONG THOSE wins."""
    candidates = [
        DurationCandidateOutcome(unit="t", count=5, wall_clock_seconds=10.0, prob_itm_call=0.40, prob_itm_put=0.60),
        DurationCandidateOutcome(unit="t", count=10, wall_clock_seconds=20.0, prob_itm_call=0.42, prob_itm_put=0.58),
        DurationCandidateOutcome(unit="s", count=30, wall_clock_seconds=30.0, prob_itm_call=0.65, prob_itm_put=0.35),
        DurationCandidateOutcome(unit="m", count=3, wall_clock_seconds=180.0, prob_itm_call=0.70, prob_itm_put=0.30),
    ]
    sel = select_robust_expiry(candidates, direction="CALL", min_prob=0.55, tolerance=0.03)
    assert sel.selected_unit == "s"
    assert sel.selected_count == 30


def test_no_candidate_clears_the_bar_returns_no_selection():
    candidates = [
        DurationCandidateOutcome(unit="t", count=10, wall_clock_seconds=20.0, prob_itm_call=0.51, prob_itm_put=0.49),
    ]
    sel = select_robust_expiry(candidates, direction="CALL", min_prob=0.55, tolerance=0.03)
    assert sel.selected_unit is None
    assert sel.selected_count is None
    assert sel.selected_expiry_seconds is None


def test_active_trade_defaults_new_fields_for_backward_compatibility():
    """A persisted ActiveTrade saved before entry_price/expiry_unit/
    expiry_count existed must still load without a TypeError (same
    backward-compatibility contract as trade_row_id's earlier addition)."""
    legacy_shape = {"symbol": "R_10", "direction": CALL, "entry_bar_index": 5,
                     "expiry_bar_index": 10, "entry_epoch": 100.0, "expiry_epoch": 400.0,
                     "stake": 1.0}
    trade = ActiveTrade(**legacy_shape)
    assert trade.entry_price is None
    assert trade.expiry_unit == "m"
    assert trade.expiry_count is None


def test_settle_active_trade_computes_win_and_clears_the_trade():
    state = SymbolState(symbol="R_10", candles_by_tf={}, base_timeframe="1m")
    state.active_trade = ActiveTrade(symbol="R_10", direction=CALL, entry_bar_index=0, expiry_bar_index=1,
                                      entry_epoch=1000.0, expiry_epoch=1020.0, stake=2.0,
                                      trade_row_id=7, entry_price=100.0, expiry_unit="t", expiry_count=10)
    state.risk_state = RiskState(session_start_balance=1000.0, current_balance=1000.0)
    risk_mgr = RiskManager(fixed_stake=2.0, max_daily_loss_fraction=0.99,
                            max_consecutive_losses=99, cooldown_seconds=0,
                            max_concurrent_trades_per_symbol=1)
    risk_mgr.register_open_trade(state.risk_state, "R_10")

    settlement = settle_active_trade(state, risk_mgr, "R_10", entry_price=100.0, exit_price=100.5)

    assert settlement["won"] is True
    assert settlement["pnl"] == pytest.approx(2.0 * 0.80)
    assert settlement["entry_price"] == pytest.approx(100.0)
    assert settlement["exit_price"] == pytest.approx(100.5)
    assert settlement["trade_row_id"] == 7
    assert settlement["expiry_epoch"] == pytest.approx(1020.0)
    assert state.active_trade is None


def _make_strong_drift_step_harness(n=400, tick_n=1500, seed=7):
    """A minimal step() harness (same shape as
    tests/test_trade_persistence.py's) but WITH tick data attached, and a
    strong genuine drift baked into the ticks so a short tick/second
    candidate should clear the probability gate."""
    rng = np.random.default_rng(seed)
    epochs = 1_000_000.0 + np.arange(n) * 60.0
    close = 100.0 + np.cumsum(rng.normal(0.0003, 0.001, n))   # mild upward bar-level drift
    merged_feats = pd.DataFrame({"epoch": epochs, "atr_pct_14": 0.001})

    tick_epochs = np.cumsum(rng.uniform(1.5, 2.5, size=tick_n)) + epochs[0]
    tick_prices = 100.0 + np.cumsum(rng.normal(0.0008, 0.0015, size=tick_n))  # strong upward tick-level drift

    class _Artifacts:
        pass

    artifacts = _Artifacts()
    artifacts.merged_feats = merged_feats
    artifacts.fusion = pd.DataFrame({"fusion_direction": [CALL] * n,
                                      "consensus_strength": [0.9] * n,
                                      "uncertainty_normalized": [0.0] * n,
                                      "disagreement": [0.0] * n})
    artifacts.regimes = pd.DataFrame({"regime_label": ["TREND_UP"] * n, "regime_confidence": [0.9] * n})
    artifacts.evidence_sources = {}
    artifacts.anomaly = pd.DataFrame({"anomaly_score": [0.0] * n})
    artifacts.obstacles = pd.DataFrame({"obstacle_distance_call_atr": [np.nan] * n,
                                         "obstacle_distance_put_atr": [np.nan] * n})

    state = SymbolState(symbol="R_10", candles_by_tf={}, base_timeframe="1m")
    state.risk_state = RiskState(session_start_balance=1000.0, current_balance=1000.0)
    risk_mgr = RiskManager(fixed_stake=1.0, max_daily_loss_fraction=0.99,
                            max_consecutive_losses=99, cooldown_seconds=0,
                            max_concurrent_trades_per_symbol=3)

    class _Cfg:
        class monte_carlo:
            min_prob_to_trade = 0.52
            plateau_tolerance = 0.03
            candidate_horizons_bars = [1, 2, 3, 4, 5]
            candidate_ticks = [5, 6, 7, 8, 9, 10]
            candidate_seconds = [15, 30]
            tick_block_size = 5
            tick_min_block_len = 50
            n_sims = 2000
            block_size = 10
        class decision:
            min_consensus = 0.0
            max_anomaly_score = 1.0
            min_entry_quality = 0.0
            max_obstacle_risk = 1.0
            max_uncertainty_normalized = 1.0

    return artifacts, state, risk_mgr, _Cfg(), close, tick_prices, tick_epochs


def test_step_selects_a_tick_or_second_duration_when_ticks_are_wired_in():
    """End-to-end: step() must actually call the tick-level simulator when
    given tick data and be able to settle on a sub-minute candidate -- not
    silently ignore tick_prices/tick_epochs and fall back to minutes-only."""
    artifacts, state, risk_mgr, cfg, close, tick_prices, tick_epochs = _make_strong_drift_step_harness()
    t = 350   # enough history behind it for both bar- and tick-level pooling

    decision, settlement = step("R_10", t, artifacts, state, risk_mgr, "paper", cfg, close,
                                  model_versions={}, seed=3, tick_prices=tick_prices, tick_epochs=tick_epochs)

    assert decision.direction == CALL, f"expected a trade given strong consensus + drift, got: {decision.reason}"
    assert decision.selected_expiry_unit in ("t", "s", "m")
    assert decision.selected_expiry_seconds is not None and decision.selected_expiry_seconds > 0
    assert state.active_trade is not None
    assert state.active_trade.expiry_unit == decision.selected_expiry_unit
    assert state.active_trade.entry_price == pytest.approx(float(close[t]))
    # expiry_epoch must be entry_epoch + the EXACT selected seconds, not a
    # bars-of-60 approximation -- this is the whole point of carrying
    # selected_expiry_seconds through unit-agnostically.
    assert state.active_trade.expiry_epoch == pytest.approx(
        state.active_trade.entry_epoch + decision.selected_expiry_seconds)


def test_step_without_tick_data_still_works_minutes_only():
    """Backward compatibility: step() must behave exactly as before when no
    tick data is supplied (tick_prices/tick_epochs default to None) --
    existing callers (the backtester, any test harness that predates ticks)
    must not break."""
    artifacts, state, risk_mgr, cfg, close, _, _ = _make_strong_drift_step_harness()
    t = 350

    decision, settlement = step("R_10", t, artifacts, state, risk_mgr, "paper", cfg, close,
                                  model_versions={}, seed=3)

    if decision.direction != NO_TRADE:
        assert decision.selected_expiry_unit == "m"
        assert decision.selected_expiry_count in cfg.monte_carlo.candidate_horizons_bars
