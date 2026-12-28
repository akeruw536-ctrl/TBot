"""
Pipeline-based paper backtest -- supersedes app/backtest_runner.py's inline
cascade. Uses engine/pipeline.py as the single authoritative decision path,
so this orchestrator and a future live/demo runner share identical decision
logic; only the data source and execution adapter differ between modes.

Also where spec section 11 (active-trade simulation) and section 23
(execution delay) actually get exercised: SymbolState.active_trade blocks
new entries until the open trade's expiry, and execution_delay_bars lets a
backtest model the gap between a signal firing and an order actually
landing.

Reproducibility metadata (spec section 37) is recorded on every run.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from app.config import EngineConfig, FusionConfig, DecisionConfig, MonteCarloConfig, RiskConfig
from data.collector import collect_symbol
from engine.pipeline import build_pipeline_artifacts, step
from engine.symbol_state import SymbolState
from models.production_model import train_production_model
from risk.risk_manager import RiskManager, RiskState


@dataclass
class ReproducibilityMetadata:
    seed: int
    symbol: str
    base_timeframe: str
    timeframes: list
    n_ticks: int
    live_split_frac: float
    config_snapshot: dict
    run_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    python_version: str = field(default_factory=platform.python_version)


@dataclass
class PipelineBacktestSummary:
    n_live_bars: int
    n_trades: int
    n_no_trade: int
    n_blocked_by_active_trade: int
    win_rate: float
    simulated_pnl: float
    final_balance: float
    halted: bool
    halt_reason: str
    decisions: list
    metadata: ReproducibilityMetadata


def run_pipeline_backtest(symbol: str = "R_10", timeframes: list[str] | None = None,
                           base_timeframe: str = "1m", n_ticks: int = 300000,
                           primary_horizon_name: str = "h5", primary_horizon_bars: int = 5,
                           live_split_frac: float = 0.7, starting_balance: float = 1000.0,
                           fixed_stake: float = 10.0, execution_delay_bars: int = 0,
                           seed: int = 0, simulate: bool = True,
                           fusion_cfg: FusionConfig = FusionConfig(),
                           decision_cfg: DecisionConfig = DecisionConfig(),
                           mc_cfg: MonteCarloConfig = MonteCarloConfig(n_sims=1500),
                           risk_cfg: RiskConfig = RiskConfig(allow_martingale=False,
                                                              max_concurrent_trades_per_symbol=1,
                                                              max_daily_loss_fraction=0.20,
                                                              max_consecutive_losses=6,
                                                              cooldown_after_loss_seconds=0),
                           registry_db_path: str | None = None,
                           ) -> PipelineBacktestSummary:
    timeframes = timeframes or [base_timeframe, "5m", "15m"]
    if base_timeframe not in timeframes:
        timeframes = [base_timeframe] + timeframes

    candles_by_tf = collect_symbol(symbol, timeframes, n_ticks, simulate=simulate)
    base_candles = candles_by_tf[base_timeframe]

    cfg = _minimal_config(timeframes, fusion_cfg, decision_cfg, mc_cfg, risk_cfg)

    split_idx = int(len(base_candles) * live_split_frac)

    # Production model trained ONLY on the training window's base-timeframe
    # features -- kept deliberately simple (single-timeframe) here; MTF
    # richness enters the DECISION primarily through the per-timeframe
    # evidence sources in engine/pipeline.py, not by inflating this one
    # model's feature count.
    from features.technical import build_all_features
    from models.targets import build_labels as _build_labels
    train_feats = build_all_features(base_candles.iloc[:split_idx])
    train_labels = _build_labels(base_candles.iloc[:split_idx], {primary_horizon_name: primary_horizon_bars})
    feature_cols = [c for c in train_feats.columns if train_feats[c].dtype.kind in "fc" and c != "epoch"]
    production_model = train_production_model(
        train_feats[feature_cols].to_numpy(dtype=float),
        train_labels[f"direction_{primary_horizon_name}"].to_numpy(dtype=float),
        feature_cols, primary_horizon_name, primary_horizon_bars,
    )
    if production_model is None:
        raise RuntimeError("Could not train a production model on the training window.")

    # Model registry (spec section 27, 39): persist full provenance for this
    # trained model rather than letting it live only as an in-memory object
    # + joblib file. Optional (registry_db_path) so unit/smoke tests that
    # don't care about persistence don't need a throwaway sqlite file.
    if registry_db_path is not None:
        from data.storage import connect as _connect, init_db as _init_db
        from models.registry import register_model as _register_model
        _init_db(registry_db_path)
        _conn = _connect(registry_db_path)
        try:
            _register_model(
                _conn, production_model, symbol=symbol,
                training_start_epoch=float(base_candles["epoch"].iloc[0]),
                training_end_epoch=float(base_candles["epoch"].iloc[split_idx - 1]),
            )
        finally:
            _conn.close()

    artifacts = build_pipeline_artifacts(candles_by_tf, base_timeframe, primary_horizon_name,
                                          primary_horizon_bars, production_model)

    risk_manager = RiskManager(fixed_stake=fixed_stake,
                                max_daily_loss_fraction=risk_cfg.max_daily_loss_fraction,
                                max_consecutive_losses=risk_cfg.max_consecutive_losses,
                                cooldown_seconds=risk_cfg.cooldown_after_loss_seconds,
                                max_concurrent_trades_per_symbol=risk_cfg.max_concurrent_trades_per_symbol)
    state = SymbolState(symbol=symbol, candles_by_tf=candles_by_tf, base_timeframe=base_timeframe,
                         risk_state=RiskState(session_start_balance=starting_balance,
                                               current_balance=starting_balance))

    close_prices = base_candles["close"].to_numpy()
    decisions = []
    n_trades, n_settled, n_wins, n_blocked = 0, 0, 0, 0

    for t in range(split_idx, len(artifacts.merged_feats) - primary_horizon_bars):
        decision, settlement = step(symbol, t, artifacts, state, risk_manager, "paper", cfg, close_prices,
                                     model_versions={"ml": production_model.version_tag}, seed=seed + t,
                                     execution_delay_bars=execution_delay_bars)
        decisions.append(decision)
        if decision.reason_factors.get("active_trade_block"):
            n_blocked += 1
        elif decision.direction != "NO_TRADE":
            n_trades += 1
        if settlement is not None:
            n_settled += 1
            n_wins += int(settlement["won"])

    win_rate = n_wins / n_settled if n_settled > 0 else float("nan")

    metadata = ReproducibilityMetadata(
        seed=seed, symbol=symbol, base_timeframe=base_timeframe, timeframes=timeframes, n_ticks=n_ticks,
        live_split_frac=live_split_frac,
        config_snapshot={"fusion": fusion_cfg.__dict__, "decision": decision_cfg.__dict__,
                          "monte_carlo": mc_cfg.__dict__, "risk": risk_cfg.__dict__},
    )

    return PipelineBacktestSummary(
        n_live_bars=len(artifacts.merged_feats) - split_idx - primary_horizon_bars,
        n_trades=n_trades, n_no_trade=len(decisions) - n_trades - n_blocked,
        n_blocked_by_active_trade=n_blocked, win_rate=win_rate,
        simulated_pnl=state.risk_state.current_balance - starting_balance,
        final_balance=state.risk_state.current_balance,
        halted=state.risk_state.halted, halt_reason=state.risk_state.halt_reason,
        decisions=decisions, metadata=metadata,
    )


def _minimal_config(timeframes, fusion_cfg, decision_cfg, mc_cfg, risk_cfg) -> EngineConfig:
    """Builds a minimal EngineConfig for fields engine/pipeline.py actually
    reads (decision thresholds, Monte Carlo settings) without requiring a
    full config.yaml round-trip inside a backtest call."""
    from app.config import ApiConfig, ModelConfig, ValidationConfig
    return EngineConfig(
        mode="paper", symbols=[], timeframes=timeframes, candidate_expiries_seconds=[],
        api=ApiConfig(ws_url="", app_id=1089, api_token_env="DERIV_API_TOKEN",
                      request_timeout_seconds=15, max_retries=3),
        data={}, features={}, regime={},
        model=ModelConfig(algorithm="hist_gradient_boosting", horizons_seconds=[], cv_splits=5,
                           min_samples_per_fold=300),
        validation=ValidationConfig(alpha=0.05, min_samples=300),
        risk=risk_cfg, logging={}, fusion=fusion_cfg, decision=decision_cfg, monte_carlo=mc_cfg, raw={},
    )
