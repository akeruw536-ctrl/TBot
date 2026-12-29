"""
The single authoritative decision pipeline (spec section 5). Every mode
(research, paper, demo) is meant to call into THIS module rather than
re-implementing the cascade -- app/backtest_runner.py's older inline version
predates this and should be considered superseded by
`run_pipeline_backtest()` below for any new work.

Pipeline, matching spec section 5's diagram:

  market data -> market state -> multi-timeframe state -> feature generation
  -> regime classification -> independent evidence engines -> model
  predictions -> calibration -> uncertainty estimation -> signal fusion
  -> entry quality -> anomaly detection -> structural obstacle analysis
  -> conditional Monte Carlo -> duration selection -> trade decision
  -> risk controls -> execution

ACTIVE-TRADE FIX (spec section 22): this is the one place that owns
`SymbolState.active_trade`. No decision is made for a symbol while a trade
opened on it is still open -- the previous architecture (app/
backtest_runner.py) registered and settled a trade within the SAME loop
iteration it was opened, which meant `max_concurrent_trades_per_symbol`
never actually blocked anything in practice (by the time the next bar was
evaluated, the count was already back to zero). Here, `step()` checks
`active_trade` FIRST, before running any evidence/fusion/Monte Carlo work
for that bar, and only settles + clears it once the bar index reaches the
trade's actual expiry.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.config import EngineConfig
from decision.trade_decision import decide_trade
from decision.trade_object import TradeDecision
from engine.symbol_state import ActiveTrade, SymbolState
from evidence.analogue_evidence import analogue_to_evidence
from evidence.ml_evidence import ml_proba_to_evidence
from evidence.momentum_evidence import compute_momentum_evidence
from evidence.price_action_evidence import build_price_action_evidence
from evidence.structure_evidence import compute_structure_evidence
from evidence.trend_evidence import compute_trend_evidence
from evidence.volatility_evidence import compute_volatility_evidence
from features.multi_timeframe import build_multi_timeframe_features
from fusion.anomaly import build_anomaly_scores
from fusion.entry_quality import score_entry_quality
from fusion.fusion import CALL, NO_TRADE, PUT, fuse_multi_evidence
from fusion.uncertainty import compute_ensemble_uncertainty
from models.production_model import ProductionModel
from models.statistical import build_statistical_pattern_features
from models.structural_targets import build_structural_obstacles
from models.targets import build_labels
from monte_carlo.conditional import simulate_conditional_outcomes
from monte_carlo.expiry_selector import DurationCandidateOutcome, select_robust_expiry
from monte_carlo.tick_level import simulate_tick_level_outcomes
from regime.classifier import classify_regime
from risk.risk_manager import RiskManager, RiskState


def extract_timeframe_view(merged_feats: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """Pulls one higher timeframe's columns back out of an MTF-merged table
    (reversing the `__{tf}` suffixing in features/multi_timeframe.py) so the
    plain evidence engines -- written against base-timeframe column names --
    can be reused unmodified against a higher timeframe's view."""
    suffix_tag = f"__{suffix}"
    cols = {c: c[: -len(suffix_tag)] for c in merged_feats.columns if c.endswith(suffix_tag)}
    view = merged_feats[list(cols.keys())].rename(columns=cols)
    view["epoch"] = merged_feats["epoch"]
    return view


@dataclass
class PipelineArtifacts:
    """Everything precomputed ONCE over the full history for a symbol --
    vectorized work that doesn't depend on where in the sequence a decision
    is being made. Only the per-bar loop (active-trade check, Monte Carlo,
    risk-manager state) is genuinely sequential."""
    merged_feats: pd.DataFrame
    regimes: pd.DataFrame
    stat_feats: pd.DataFrame
    anomaly: pd.DataFrame
    obstacles: pd.DataFrame
    fusion: pd.DataFrame
    evidence_sources: dict[str, pd.DataFrame]
    labels: pd.DataFrame
    feature_cols: list[str]


def build_pipeline_artifacts(candles_by_tf: dict[str, pd.DataFrame], base_timeframe: str,
                              primary_horizon_name: str, primary_horizon_bars: int,
                              production_model: ProductionModel,
                              correlation_window: int = 500) -> PipelineArtifacts:
    merged_feats = build_multi_timeframe_features(candles_by_tf, base_timeframe)
    labels = build_labels(candles_by_tf[base_timeframe], {primary_horizon_name: primary_horizon_bars})
    feature_cols = [c for c in merged_feats.columns if merged_feats[c].dtype.kind in "fc" and c != "epoch"]

    regimes = classify_regime(merged_feats)
    stat_feats = build_statistical_pattern_features(
        merged_feats, labels, f"future_return_{primary_horizon_name}", primary_horizon_bars,
        feature_cols=feature_cols[:15], k=20, refit_every=300, min_history=600,
    )
    anomaly = build_anomaly_scores(merged_feats, feature_cols=feature_cols[:20], refit_every=300, min_history=600)
    obstacles = build_structural_obstacles(merged_feats)

    # Base-timeframe evidence.
    evidence_sources = {
        "structure": compute_structure_evidence(merged_feats),
        "trend": compute_trend_evidence(merged_feats),
        "momentum": compute_momentum_evidence(merged_feats),
        "price_action": build_price_action_evidence(
            merged_feats, labels[f"future_return_{primary_horizon_name}"], min_history=600, refit_every=300),
    }
    # Higher-timeframe evidence -- this is what makes MTF structurally part
    # of the decision, not just extra columns buried in one ML model.
    for tf in candles_by_tf:
        if tf in (base_timeframe, "tick"):
            continue
        tf_view = extract_timeframe_view(merged_feats, tf)
        if "adx" in tf_view.columns:
            evidence_sources[f"trend_{tf}"] = compute_trend_evidence(tf_view)
        if "structure_state" in tf_view.columns:
            evidence_sources[f"structure_{tf}"] = compute_structure_evidence(tf_view)

    volatility_evidence = compute_volatility_evidence(merged_feats)

    # IMPORTANT: use the production model's OWN recorded feature_cols here,
    # not the pipeline's locally-computed `feature_cols` -- they can
    # legitimately differ (e.g. a model trained on base-timeframe-only
    # columns vs. this pipeline's full MTF-merged set), and feeding a model
    # a differently-shaped/ordered vector than it was trained on is a
    # silent-crash-or-worse bug, not a design choice. This was caught
    # exactly that way: a ValueError from sklearn on a column-count mismatch
    # the first time MTF features and a base-only-trained model were run
    # together end to end.
    ml_feature_cols = [c for c in production_model.feature_cols if c in merged_feats.columns]
    if len(ml_feature_cols) != len(production_model.feature_cols):
        missing = set(production_model.feature_cols) - set(ml_feature_cols)
        raise ValueError(f"production_model expects columns not present in merged_feats: {missing}")
    # Was a `for t in range(len(merged_feats))` loop calling
    # predict_proba_row once per row (~4000 individual sklearn predict_proba
    # calls per symbol per cycle at the live ROLLING_WINDOW_BARS size) --
    # predict_proba_batch does the exact same per-row computation in one
    # vectorized call. See its docstring for the production incident this
    # was part of.
    X_full = merged_feats[ml_feature_cols].to_numpy(dtype=float)
    batch_proba = production_model.predict_proba_batch(X_full)   # (n_rows, n_classes), columns in model.classes_ order
    class_to_col = {int(c): i for i, c in enumerate(production_model.model.classes_)}
    valid_mask = ~np.isnan(X_full).any(axis=1)
    # Matches the old per-row dict's `.get(1, 0.0)` / `.get(-1, 0.0)` exactly:
    # a row with usable (non-NaN) features always gets a real number -- 0.0
    # if that class simply isn't one the model learned -- and only a row
    # with NaN features stays NaN.
    ml_proba = np.full((len(merged_feats), 2), np.nan)
    ml_proba[valid_mask, 0] = batch_proba[valid_mask, class_to_col[1]] if 1 in class_to_col else 0.0
    ml_proba[valid_mask, 1] = batch_proba[valid_mask, class_to_col[-1]] if -1 in class_to_col else 0.0
    p_up = pd.Series(np.nan_to_num(ml_proba[:, 0], nan=0.0), index=merged_feats.index)
    p_down = pd.Series(np.nan_to_num(ml_proba[:, 1], nan=0.0), index=merged_feats.index)
    evidence_sources["ml"] = ml_proba_to_evidence(p_up, p_down)
    evidence_sources["analogue"] = analogue_to_evidence(
        stat_feats["analogue_mean_outcome"], stat_feats["analogue_agreement"], stat_feats["analogue_count"])

    fusion = fuse_multi_evidence(evidence_sources, volatility_evidence, regimes["regime_label"],
                                  regimes["regime_confidence"], correlation_window=correlation_window)
    uncertainty = compute_ensemble_uncertainty(evidence_sources, correlation_window=correlation_window)
    fusion = fusion.join(uncertainty)

    return PipelineArtifacts(merged_feats=merged_feats, regimes=regimes, stat_feats=stat_feats,
                              anomaly=anomaly, obstacles=obstacles, fusion=fusion,
                              evidence_sources=evidence_sources, labels=labels, feature_cols=feature_cols)


def _bar_seconds(epoch_series: pd.Series) -> float:
    """Median spacing between consecutive bars' epochs. Used to convert a
    duration in bars into a duration in wall-clock seconds, so trade expiry
    can be tracked by epoch (stable across independently-refetched rolling
    windows in live mode) instead of by array position (only stable within
    a single persistent array, as in the one-shot backtester)."""
    diffs = epoch_series.diff().dropna()
    if diffs.empty:
        return 60.0   # fallback: assume 1m bars if we can't infer spacing
    med = float(diffs.median())
    return med if med > 0 else 60.0


def _locate_epoch(epochs: np.ndarray, target_epoch: float, bar_seconds: float) -> int | None:
    """Index of the first row at/after target_epoch, or None if target_epoch
    doesn't fall within [epochs[0], epochs[-1] + ~1 bar] -- i.e. the row has
    scrolled out of the current (possibly freshly-refetched) window, or
    hasn't arrived yet."""
    if len(epochs) == 0:
        return None
    idx = int(np.searchsorted(epochs, target_epoch, side="left"))
    if idx >= len(epochs):
        return None
    if abs(epochs[idx] - target_epoch) > bar_seconds * 1.5 and idx > 0 and epochs[idx] > target_epoch:
        # No bar close enough to target_epoch; the closest one *before* it
        # (if any) would understate the index -- treat as not-found rather
        # than silently using a mismatched row.
        if idx == 0 or abs(epochs[idx - 1] - target_epoch) > bar_seconds * 1.5:
            return None
    return idx


def settle_active_trade(state: SymbolState, risk_manager: RiskManager, symbol: str,
                         entry_price: float, exit_price: float, payout_fraction: float = 0.80) -> dict:
    """Computes win/loss + PnL for state.active_trade given its actual entry
    and exit prices, applies it to risk_state via record_outcome, clears
    active_trade, and returns the settlement dict in the same shape step()
    has always produced.

    PULLED OUT ON ITS OWN (2026-12-29, tick/second duration support): a
    tick/second contract can resolve in a few seconds -- far sooner than the
    next 1-minute candle close that would otherwise trigger step()'s
    settlement check -- so app/live_runner.py now ALSO polls for an expired
    active_trade on every cycle (every poll_interval_seconds, independent of
    whether a new candle has closed) using the latest live tick price, and
    needs the exact same win/pnl logic step()'s own bar-driven settlement
    path uses. Factoring it out here means there is only ever one place
    that logic lives, rather than a second copy that could quietly drift out
    of sync with this one (and, concretely, risk/martingale state would
    otherwise be stale for up to ~poll_interval_seconds * missed cycles on
    every sub-minute trade if nothing polled faster than the candle cadence)."""
    trade = state.active_trade
    won = (exit_price > entry_price) if trade.direction == CALL else (exit_price < entry_price)
    pnl = trade.stake * payout_fraction if won else -trade.stake
    state.risk_state = risk_manager.record_outcome(state.risk_state, symbol, won, pnl)
    settlement = {"won": won, "pnl": pnl, "entry_price": entry_price, "exit_price": exit_price,
                  "trade_row_id": trade.trade_row_id, "expiry_epoch": trade.expiry_epoch}
    state.active_trade = None
    return settlement


def step(symbol: str, t: int, artifacts: PipelineArtifacts, state: SymbolState,
         risk_manager: RiskManager, mode: str, cfg: EngineConfig, close_prices: np.ndarray,
         model_versions: dict, execution_delay_bars: int = 0,
         seed: int | None = None,
         tick_prices: np.ndarray | None = None,
         tick_epochs: np.ndarray | None = None) -> tuple[TradeDecision, dict | None]:
    """One bar's worth of the full pipeline, respecting active-trade
    blocking. `t` indexes into `artifacts.merged_feats`/`close_prices`.
    Returns (decision, settlement) -- settlement is None unless a
    PREVIOUSLY open trade settled on this exact call, in which case it's
    {"won": bool, "pnl": float} (the only place win/loss outcomes are
    computed, so callers never need to re-derive them from balance deltas)."""
    epoch = float(artifacts.merged_feats["epoch"].iloc[t]) if "epoch" in artifacts.merged_feats.columns else float(t)
    settlement = None

    # Settle a previous trade once its expiry epoch has arrived. Epoch-based
    # (not `t >= expiry_bar_index`) because in live mode `artifacts` is
    # rebuilt every cycle from a freshly-refetched, fixed-size ROLLING
    # window of the most recent candles -- its length (and therefore "the
    # last index") stays roughly constant forever once the window first
    # fills, so an ever-growing index could sit below `expiry_bar_index`
    # indefinitely even as real time and real candles keep arriving. Epoch
    # is stable across independently-refetched windows.
    if state.active_trade is not None and "epoch" in artifacts.merged_feats.columns \
            and epoch >= state.active_trade.expiry_epoch:
        epochs = artifacts.merged_feats["epoch"].to_numpy()
        bar_secs = _bar_seconds(artifacts.merged_feats["epoch"])
        exit_idx = _locate_epoch(epochs, state.active_trade.expiry_epoch, bar_secs)
        # entry_price now travels directly on ActiveTrade (2026-12-29,
        # tick/second duration support -- see engine/symbol_state.py), so it
        # no longer needs to be re-located by epoch here; fall back to the
        # old epoch-lookup only for a trade persisted before that field
        # existed (entry_price is None), so an in-flight trade across a
        # deploy still settles instead of being silently dropped.
        entry_price = state.active_trade.entry_price
        if entry_price is None:
            entry_idx = _locate_epoch(epochs, state.active_trade.entry_epoch, bar_secs)
            if entry_idx is not None and entry_idx < len(close_prices):
                entry_price = float(close_prices[entry_idx])
        if entry_price is not None and exit_idx is not None and exit_idx < len(close_prices):
            # entry/exit price and trade_row_id travel with the settlement
            # so the caller (app/live_runner.py) can write the completed
            # trade back to storage without re-deriving these itself -- see
            # data/storage.py's update_trade_result().
            settlement = settle_active_trade(state, risk_manager, symbol, entry_price, float(close_prices[exit_idx]))
        else:
            # Entry/exit row has scrolled out of the current window (or some
            # other data gap) -- we genuinely don't know the outcome. Clear
            # the trade anyway: leaving it active would permanently block
            # this symbol (the original bug), and fabricating a result
            # would violate the no-fabricated-edge discipline of this
            # project. settlement stays None; the gap is still logged by
            # the caller as "no settlement reported" rather than silently
            # swallowed.
            state.active_trade = None
    elif state.active_trade is not None and "epoch" not in artifacts.merged_feats.columns \
            and t >= state.active_trade.expiry_bar_index:
        # No epoch column available at all (shouldn't happen outside
        # synthetic/unit-test artifacts) -- fall back to the old
        # index-based check rather than never settling.
        entry_t = state.active_trade.entry_bar_index
        exit_t = state.active_trade.expiry_bar_index
        entry_price = state.active_trade.entry_price
        if entry_price is None and entry_t < len(close_prices):
            entry_price = float(close_prices[entry_t])
        if entry_price is not None and exit_t < len(close_prices):
            settlement = settle_active_trade(state, risk_manager, symbol, entry_price, float(close_prices[exit_t]))
        else:
            state.active_trade = None

    # ACTIVE-TRADE BLOCK: refuse to even evaluate a new decision while a
    # trade on this symbol is still open -- the fix for spec section 22.
    if state.active_trade is not None:
        return TradeDecision(symbol=symbol, epoch=epoch, mode=mode, direction=NO_TRADE,
                              reason=f"Trade already active on {symbol} until bar {state.active_trade.expiry_bar_index} "
                                     f"(entered bar {state.active_trade.entry_bar_index}, "
                                     f"direction {state.active_trade.direction}); not evaluating a new entry.",
                              reason_factors={"active_trade_block": True}, model_versions=model_versions), settlement

    fusion_row = artifacts.fusion.iloc[t].to_dict()
    regime_row = artifacts.regimes.iloc[t].to_dict()

    # Immutable decision snapshot (spec section 26): every evidence source's
    # state label plus the full regime probability vector at this bar, so
    # "why did the engine (not) trade" is fully reconstructable from the
    # logged decision alone, not just the final fused number.
    snapshot = {
        "evidence_states": {name: artifacts.evidence_sources[name]["state"].iloc[t]
                             for name in artifacts.evidence_sources},
        "regime_probabilities": {k: v for k, v in regime_row.items()
                                  if k not in ("regime_label", "regime_confidence", "model_id")},
    }
    entry_quality_row = score_entry_quality(
        artifacts.merged_feats.iloc[[t]],
        pd.Series([1 if fusion_row["fusion_direction"] == CALL else (-1 if fusion_row["fusion_direction"] == PUT else 0)]),
    ).iloc[0].to_dict()
    anomaly_row = artifacts.anomaly.iloc[t].to_dict()
    obstacle_row = artifacts.obstacles.iloc[t].to_dict()

    expiry_selection = select_robust_expiry([], direction=fusion_row["fusion_direction"],
                                             min_prob=cfg.monte_carlo.min_prob_to_trade,
                                             tolerance=cfg.monte_carlo.plateau_tolerance)
    if fusion_row["fusion_direction"] != NO_TRADE:
        hist_returns = pd.Series(close_prices[:t]).pct_change().to_numpy()  # strictly causal
        regime_labels_hist = artifacts.regimes["regime_label"].iloc[:t].to_numpy()
        current_regime = str(artifacts.regimes["regime_label"].iloc[t])

        atr_pct = artifacts.merged_feats.get("atr_pct_14", pd.Series(np.nan, index=artifacts.merged_feats.index)).iloc[t]
        target_pct = invalidation_pct = None
        if atr_pct == atr_pct:  # not NaN
            obstacle_key = "obstacle_distance_call_atr" if fusion_row["fusion_direction"] == CALL else "obstacle_distance_put_atr"
            obstacle_atr = obstacle_row.get(obstacle_key, np.nan)
            if obstacle_atr == obstacle_atr and np.isfinite(obstacle_atr):
                target_pct = float(min(obstacle_atr, 3.0) * atr_pct)   # structural obstacle as the target
            invalidation_pct = float(1.5 * atr_pct)                     # fixed-ATR invalidation distance

        bar_secs_for_candidates = (_bar_seconds(artifacts.merged_feats["epoch"])
                                    if "epoch" in artifacts.merged_feats.columns else 60.0)
        bar_outcomes = simulate_conditional_outcomes(
            hist_returns, regime_labels_hist, current_regime, cfg.monte_carlo.candidate_horizons_bars,
            direction=fusion_row["fusion_direction"], target_distance_pct=target_pct,
            invalidation_distance_pct=invalidation_pct, n_sims=cfg.monte_carlo.n_sims,
            block_size=cfg.monte_carlo.block_size, seed=seed,
        )
        candidates = [
            DurationCandidateOutcome(unit="m", count=o.horizon_bars,
                                      wall_clock_seconds=o.horizon_bars * bar_secs_for_candidates,
                                      prob_itm_call=o.prob_itm_call, prob_itm_put=o.prob_itm_put,
                                      prob_target_hit=(o.prob_target_hit if o.prob_target_hit == o.prob_target_hit else None),
                                      prob_invalidation_hit=(o.prob_invalidation_hit
                                                              if o.prob_invalidation_hit == o.prob_invalidation_hit else None))
            for o in bar_outcomes
        ]

        # Tick/second-duration candidates (2026-12-29): a REAL tick-level
        # probability model (monte_carlo/tick_level.py), bootstrapped from
        # the live raw tick stream handed to step() by app/live_runner.py --
        # NOT an approximation derived from the 1-minute bar model above,
        # which is answering a different question (what happens over a full
        # minute) than a 10-tick or 30-second contract needs answered.
        # Requires at least one prior bar to label ticks with a regime (see
        # monte_carlo/tick_level.py's map_ticks_to_bar_regimes); skipped
        # gracefully (not an error) during the first bar or two of a fresh
        # symbol, same warm-up tolerance the rest of this pipeline already
        # has for regime/ML/anomaly state.
        tick_outcomes = []
        if tick_prices is not None and tick_epochs is not None and len(tick_prices) > 1 \
                and "epoch" in artifacts.merged_feats.columns:
            bar_epochs_hist = artifacts.merged_feats["epoch"].iloc[:t].to_numpy()
            bar_regime_labels_hist = regime_labels_hist
            if len(bar_epochs_hist) > 0:
                tick_outcomes = simulate_tick_level_outcomes(
                    tick_prices, tick_epochs, bar_epochs_hist, bar_regime_labels_hist, current_regime,
                    direction=fusion_row["fusion_direction"],
                    candidate_ticks=cfg.monte_carlo.candidate_ticks,
                    candidate_seconds=cfg.monte_carlo.candidate_seconds,
                    n_sims=cfg.monte_carlo.n_sims, block_size=cfg.monte_carlo.tick_block_size,
                    min_block_len=cfg.monte_carlo.tick_min_block_len, seed=seed,
                )
                candidates += [
                    DurationCandidateOutcome(unit=o.unit, count=o.count, wall_clock_seconds=o.wall_clock_seconds,
                                              prob_itm_call=o.prob_itm_call, prob_itm_put=o.prob_itm_put)
                    for o in tick_outcomes
                ]

        expiry_selection = select_robust_expiry(candidates, direction=fusion_row["fusion_direction"],
                                                 min_prob=cfg.monte_carlo.min_prob_to_trade,
                                                 tolerance=cfg.monte_carlo.plateau_tolerance)
        if candidates:
            conditioning = (tick_outcomes[0].conditioning if tick_outcomes
                             else (bar_outcomes[0].conditioning if bar_outcomes else "n/a"))
            snapshot["monte_carlo"] = {
                "conditioning": conditioning,
                "candidates": [{"unit": c.unit, "count": c.count, "wall_clock_seconds": c.wall_clock_seconds,
                                 "prob_itm_call": c.prob_itm_call, "prob_itm_put": c.prob_itm_put,
                                 "prob_target_hit": c.prob_target_hit, "prob_invalidation_hit": c.prob_invalidation_hit}
                                for c in candidates],
            }

    decision = decide_trade(
        symbol=symbol, epoch=epoch, mode=mode, fusion_row=fusion_row, entry_quality_row=entry_quality_row,
        anomaly_row=anomaly_row, obstacle_row=obstacle_row, expiry_selection=expiry_selection,
        regime_row=regime_row, risk_manager=risk_manager, risk_state=state.risk_state,
        model_versions=model_versions, min_consensus=cfg.decision.min_consensus,
        max_anomaly_score=cfg.decision.max_anomaly_score, min_entry_quality=cfg.decision.min_entry_quality,
        max_obstacle_risk=cfg.decision.max_obstacle_risk, max_uncertainty=cfg.decision.max_uncertainty_normalized,
        extra_snapshot=snapshot,
    )

    if decision.direction != NO_TRADE:
        # duration_seconds is now the authoritative, unit-agnostic value
        # (2026-12-29: ticks/seconds/minutes) -- expiry_epoch is computed
        # directly from it, exactly, regardless of unit. entry_bar_index/
        # expiry_bar_index remain only for debug display and for the
        # bar-stepping backtester (which has no finer-than-1-bar historical
        # data to settle a sub-bar-length contract against, so a tick/second
        # duration necessarily rounds UP to "the next bar" there -- live
        # mode settles it properly via the real wall-clock expiry_epoch and
        # app/live_runner.py's fast settlement-poll path instead).
        duration_seconds = decision.selected_expiry_seconds or 300.0   # 5-minute fallback matches the new cap
        bar_secs = _bar_seconds(artifacts.merged_feats["epoch"]) if "epoch" in artifacts.merged_feats.columns else 60.0
        h = max(1, int(round(duration_seconds / bar_secs)))
        entry_t = t + execution_delay_bars   # spec section 23: signal time != execution time
        exit_t = entry_t + h
        if "epoch" in artifacts.merged_feats.columns and entry_t < len(artifacts.merged_feats):
            entry_epoch_actual = float(artifacts.merged_feats["epoch"].iloc[entry_t])
        else:
            entry_epoch_actual = epoch + execution_delay_bars * bar_secs
        expiry_epoch = entry_epoch_actual + duration_seconds
        entry_price_actual = float(close_prices[entry_t]) if entry_t < len(close_prices) else float(close_prices[-1])
        state.risk_state = risk_manager.register_open_trade(state.risk_state, symbol)
        state.active_trade = ActiveTrade(symbol=symbol, direction=decision.direction,
                                          entry_bar_index=entry_t, expiry_bar_index=exit_t,
                                          entry_epoch=entry_epoch_actual, expiry_epoch=expiry_epoch,
                                          stake=decision.stake, entry_price=entry_price_actual,
                                          expiry_unit=decision.selected_expiry_unit or "m",
                                          expiry_count=decision.selected_expiry_count)

    return decision, settlement
