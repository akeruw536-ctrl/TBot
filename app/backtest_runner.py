"""
Paper-mode backtest runner (spec section 45: paper mode is mandatory before
live). Simulates exactly what a deployed engine would have done, bar by
bar, over a held-out "live" stretch of history it never trained on.

HARD TRAIN/LIVE SPLIT: `live_split_frac` divides history into a training
window (used ONCE to fit the production model) and a "live" window that is
then walked forward bar by bar as if each bar were just arriving. The
production model, having been fit only on the training window, has
genuinely never seen the live window -- this is what makes the simulated
P&L meaningful rather than circular. The statistical-analogue and anomaly
modules are safe to run over the FULL sequence regardless of this split,
because they are internally causal per-row already (verified by
tests/test_no_lookahead.py); the split exists specifically to keep the ML
model itself honest.

Monte Carlo simulation and full gate evaluation only run on bars where the
fusion layer already proposes a non-NO_TRADE direction with workable
consensus -- running 5000-path block bootstraps on every single bar
regardless of whether there's even a candidate signal would be exactly the
"not 1M sims per tick" waste spec section 47 warns against.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from data.historical import simulate_ticks, build_candles
from features.technical import build_all_features
from models.targets import build_labels
from models.statistical import build_statistical_pattern_features
from models.production_model import train_production_model
from models.structural_targets import build_structural_obstacles
from regime.classifier import classify_regime
from fusion.anomaly import build_anomaly_scores
from fusion.entry_quality import score_entry_quality
from fusion.fusion import fuse_signals, FusionWeights, CALL, PUT, NO_TRADE
from monte_carlo.engine import simulate_expiry_outcomes
from monte_carlo.expiry_selector import DurationCandidateOutcome, select_robust_expiry
from decision.trade_decision import decide_trade
from risk.risk_manager import RiskManager, RiskState


@dataclass
class BacktestSummary:
    n_live_bars: int
    n_trades: int
    n_no_trade: int
    win_rate: float
    simulated_pnl: float
    final_balance: float
    halted: bool
    halt_reason: str
    decisions: list = field(default_factory=list)


def run_paper_backtest(symbol: str = "R_10", n_ticks: int = 300000, timeframe: str = "1m",
                        primary_horizon_name: str = "h5", primary_horizon_bars: int = 5,
                        live_split_frac: float = 0.7, mc_candidate_horizons: tuple = (3, 5, 10, 20, 30),
                        mc_n_sims: int = 2000, mc_block_size: int = 8,
                        starting_balance: float = 1000.0, fixed_stake: float = 10.0,
                        seed: int = 0, simulate: bool = True, candles: pd.DataFrame | None = None
                        ) -> BacktestSummary:
    if candles is None:
        if not simulate:
            raise ValueError("Live data collection is blocked in this environment; pass `candles` explicitly "
                              "(e.g. collected locally and loaded) or leave simulate=True for a pipeline sanity check.")
        candles = build_candles(simulate_ticks(symbol, n_ticks, seed=seed), timeframe)

    feats = build_all_features(candles)
    labels = build_labels(candles, {primary_horizon_name: primary_horizon_bars})
    feature_cols = [c for c in feats.columns if feats[c].dtype.kind in "fc" and c != "epoch"]

    split_idx = int(len(feats) * live_split_frac)

    # Statistical/anomaly modules: internally causal per-row, safe over the
    # full sequence (tests/test_no_lookahead.py verifies this explicitly).
    stat_feats = build_statistical_pattern_features(
        feats, labels, f"future_return_{primary_horizon_name}", primary_horizon_bars,
        feature_cols=feature_cols[:15], k=20, refit_every=300, min_history=min(600, split_idx - 10),
    )
    anomaly = build_anomaly_scores(feats, feature_cols=feature_cols[:20], refit_every=300,
                                    min_history=min(600, split_idx - 10))
    regimes = classify_regime(feats)
    obstacles = build_structural_obstacles(feats)

    # ML model: fit ONCE on the training window only.
    X_train = feats.iloc[:split_idx][feature_cols].to_numpy(dtype=float)
    y_train = labels.iloc[:split_idx][f"direction_{primary_horizon_name}"].to_numpy(dtype=float)
    production_model = train_production_model(X_train, y_train, feature_cols,
                                                primary_horizon_name, primary_horizon_bars)
    if production_model is None:
        return BacktestSummary(0, 0, 0, float("nan"), 0.0, starting_balance, True,
                                "Could not train a production model on the training window (insufficient data).")

    close = candles["close"].to_numpy()
    returns_full = candles["close"].pct_change().to_numpy()

    risk_manager = RiskManager(fixed_stake=fixed_stake, max_daily_loss_fraction=0.20,
                                max_consecutive_losses=6, cooldown_seconds=0,
                                max_concurrent_trades_per_symbol=1)
    risk_state = RiskState(session_start_balance=starting_balance, current_balance=starting_balance)

    decisions = []
    n_trades, n_wins = 0, 0
    entry_quality_cache: dict[str, pd.DataFrame] = {}

    for t in range(split_idx, len(feats) - primary_horizon_bars):
        row_feats = feats.iloc[[t]]
        ml_proba = production_model.predict_proba_row(feats.iloc[t][feature_cols].to_numpy(dtype=float))
        p_up = ml_proba.get(1, 0.0) if ml_proba else 0.0
        p_down = ml_proba.get(-1, 0.0) if ml_proba else 0.0

        fusion_out = fuse_signals(
            pd.Series([p_up]), pd.Series([p_down]),
            pd.Series([stat_feats["analogue_mean_outcome"].iloc[t]]),
            pd.Series([stat_feats["analogue_agreement"].iloc[t]]),
            pd.Series([stat_feats["analogue_count"].iloc[t]]),
            pd.Series([regimes["regime_label"].iloc[t]]),
            pd.Series([regimes["regime_confidence"].iloc[t]]),
            weights=FusionWeights(),
        ).iloc[0]

        proposed_dir_numeric = 1 if fusion_out["fusion_direction"] == CALL else (
            -1 if fusion_out["fusion_direction"] == PUT else 0)
        eq_row = score_entry_quality(row_feats, pd.Series([proposed_dir_numeric])).iloc[0]

        expiry_selection = select_robust_expiry([], direction=fusion_out["fusion_direction"])
        if fusion_out["fusion_direction"] != NO_TRADE and proposed_dir_numeric != 0:
            hist_returns = returns_full[:t]  # strictly causal: only data before this decision bar
            outcomes = simulate_expiry_outcomes(hist_returns, list(mc_candidate_horizons),
                                                 n_sims=mc_n_sims, block_size=mc_block_size, seed=seed + t)
            # This legacy path (superseded by engine/pipeline.py's
            # run_pipeline_backtest -- see that module's docstring) only
            # ever simulates 1-minute-bar horizons, so each bar converts to
            # exactly 60 wall-clock seconds for the now unit-aware selector
            # (2026-12-29: select_robust_expiry compares candidates across
            # ticks/seconds/minutes by wall_clock_seconds; this path has no
            # tick-level data to offer it, so it only ever supplies minute
            # candidates).
            candidates = [DurationCandidateOutcome(unit="m", count=o.horizon_bars,
                                                    wall_clock_seconds=float(o.horizon_bars * 60),
                                                    prob_itm_call=o.prob_itm_call, prob_itm_put=o.prob_itm_put)
                          for o in outcomes]
            expiry_selection = select_robust_expiry(candidates, direction=fusion_out["fusion_direction"])

        decision = decide_trade(
            symbol=symbol, epoch=float(feats["epoch"].iloc[t]) if "epoch" in feats.columns else float(t),
            mode="paper", fusion_row=fusion_out.to_dict(), entry_quality_row=eq_row.to_dict(),
            anomaly_row=anomaly.iloc[t].to_dict(), obstacle_row=obstacles.iloc[t].to_dict(),
            expiry_selection=expiry_selection, regime_row=regimes.iloc[t].to_dict(),
            risk_manager=risk_manager, risk_state=risk_state,
            model_versions={"ml": production_model.version_tag},
        )
        decisions.append(decision)

        if decision.direction != NO_TRADE:
            risk_state = risk_manager.register_open_trade(risk_state, symbol)
            h = (int(round(decision.selected_expiry_seconds / 60)) if decision.selected_expiry_seconds
                 else primary_horizon_bars) or primary_horizon_bars
            if t + h >= len(close):
                risk_state.open_trade_count_by_symbol[symbol] = max(
                    0, risk_state.open_trade_count_by_symbol.get(symbol, 0) - 1)
                continue
            actual_return = (close[t + h] - close[t]) / close[t]
            won = (actual_return > 0) if decision.direction == CALL else (actual_return < 0)
            # Binary-option-style payout approximation for paper P&L: win
            # pays `payout_fraction` of stake, loss forfeits the stake.
            payout_fraction = 0.80
            pnl = decision.stake * payout_fraction if won else -decision.stake
            risk_state = risk_manager.record_outcome(risk_state, symbol, won, pnl)
            n_trades += 1
            n_wins += int(won)

    return BacktestSummary(
        n_live_bars=len(feats) - split_idx - primary_horizon_bars,
        n_trades=n_trades, n_no_trade=len(decisions) - n_trades,
        win_rate=(n_wins / n_trades) if n_trades > 0 else float("nan"),
        simulated_pnl=risk_state.current_balance - starting_balance,
        final_balance=risk_state.current_balance,
        halted=risk_state.halted, halt_reason=risk_state.halt_reason,
        decisions=decisions,
    )
