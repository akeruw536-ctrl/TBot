"""
Live Runner -- the long-running worker process Railway (or any host) runs
as the deployed service. Nothing before this file in the project runs
continuously: app/backtest_runner.py and app/pipeline_backtest.py each
process one historical window and exit. This is the first entrypoint that
streams from Deriv and keeps making decisions indefinitely.

SAFETY (two independent switches, both required to place a real order):
  1. config.yaml / CONFIG_MODE env var must be "live" (app/config.py's
     require_live_opt_in enforces this inside execution/adapters.py itself,
     not just at startup, so a config reload mid-run can't silently
     escalate).
  2. The environment variable LIVE_TRADING_CONFIRMED must be exactly "yes".
     This project has NEVER run against a real Deriv socket before this
     file was written (the development sandbox blocks api.derivws.com
     outbound) -- DerivClient's auth, proposal, and buy_contract paths are
     implemented against Deriv's documented API shape but are UNVALIDATED
     against a live connection. The first run of this process against a
     real account is, whether intended or not, also the first-ever
     connectivity/auth/order-placement test of this code. This second,
     explicit env var exists so that fact can never be papered over by a
     one-line config change -- someone has to deliberately set it.

Nothing else about risk changes based on local vs. deployed: fixed staking,
no Martingale, max-daily-loss/max-consecutive-loss halts, and the decision
engine's NO_TRADE-by-default gates (risk/risk_manager.py,
decision/trade_decision.py) all still apply exactly as they do in
paper/demo mode.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

from app.config import load_config, require_live_opt_in
from data.storage import connect, init_db
from decision.trade_decision import decide_trade
from engine.pipeline import build_pipeline_artifacts, step, PipelineArtifacts
from engine.symbol_state import SymbolState
from execution.adapters import PaperExecution, DemoExecution, LiveExecution
from execution.deriv_api import build_client_from_config, DerivClient
from models.production_model import train_production_model
from models.registry import register_model
from monitoring.json_logger import DecisionLogger, format_decision_block
from risk.risk_manager import RiskManager, RiskState
from data.historical import TIMEFRAME_SECONDS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                     stream=sys.stdout)
logger = logging.getLogger("live_runner")

ROLLING_WINDOW_BARS = int(os.environ.get("ROLLING_WINDOW_BARS", "4000"))
RETRAIN_EVERY_N_CYCLES = int(os.environ.get("RETRAIN_EVERY_N_CYCLES", "200"))
DB_PATH = os.environ.get("DB_PATH", "data/live_state.sqlite3")
STAKE = float(os.environ.get("FIXED_STAKE", "1.0"))
STARTING_BALANCE = float(os.environ.get("ASSUMED_STARTING_BALANCE", "1000.0"))

# Martingale staking, enabled only if BOTH are set to meaningful values
# (factor > 1.0 and level > 0) -- see risk/risk_manager.py's module
# docstring for what this reverses and why. MARTINGALE_LEVEL is the cycle
# length: stake resets to FIXED_STAKE after this many consecutive losses
# without a win, rather than scaling indefinitely.
MARTINGALE_FACTOR = float(os.environ.get("MARTINGALE_FACTOR", "1.0"))
MARTINGALE_LEVEL = int(os.environ.get("MARTINGALE_LEVEL", "0"))
ALLOW_MARTINGALE = MARTINGALE_FACTOR > 1.0 and MARTINGALE_LEVEL > 0


def _candles_to_df(candle_dicts: list[dict]) -> pd.DataFrame:
    """Matches data/historical.py:build_candles()'s exact column shape
    (epoch, time, open, high, low, close, price) so this plugs into
    everything downstream -- features, regime, evidence -- unmodified."""
    df = pd.DataFrame(candle_dicts)
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
    df["price"] = df["close"]
    return df[["epoch", "time", "open", "high", "low", "close", "price"]]


async def _fetch_all_timeframes(client: DerivClient, symbol: str, timeframes: list[str],
                                 count: int) -> dict[str, pd.DataFrame]:
    out = {}
    for tf in timeframes:
        secs = TIMEFRAME_SECONDS[tf]
        candles = await client.get_candle_history(symbol, secs, count)
        out[tf] = _candles_to_df(candles)
    return out


def _train_model(base_candles: pd.DataFrame, primary_horizon_name: str, primary_horizon_bars: int):
    from features.technical import build_all_features
    from models.targets import build_labels
    feats = build_all_features(base_candles)
    labels = build_labels(base_candles, {primary_horizon_name: primary_horizon_bars})
    feature_cols = [c for c in feats.columns if feats[c].dtype.kind in "fc" and c != "epoch"]
    valid = feats.index.intersection(labels.dropna().index)
    if len(valid) < 200:
        return None
    return train_production_model(
        feats.loc[valid, feature_cols].to_numpy(dtype=float),
        labels.loc[valid, f"direction_{primary_horizon_name}"].to_numpy(dtype=float),
        feature_cols, primary_horizon_name, primary_horizon_bars,
    )


def _build_execution_adapter(cfg, client: DerivClient | None):
    if cfg.mode == "live":
        require_live_opt_in(cfg)   # redundant with the check below, but keep the engine's own gate authoritative
        if os.environ.get("LIVE_TRADING_CONFIRMED") != "yes":
            raise RuntimeError(
                "cfg.mode is 'live' but LIVE_TRADING_CONFIRMED is not set to 'yes'. "
                "This is a deliberate second safety switch -- set the environment variable "
                "explicitly if you intend to place real-money orders."
            )
        logger.warning("LIVE MODE CONFIRMED -- this process will place real-money orders on a real account.")
        return LiveExecution(client, cfg)
    if cfg.mode == "demo":
        return DemoExecution(client)
    return PaperExecution()   # research/paper -- no network order placement at all


class _SymbolRuntime:
    """Per-symbol bookkeeping the multi-symbol loop needs between cycles --
    its own candle cache, model, SymbolState (active-trade tracking), and
    last-seen-epoch (so each symbol only re-decides on ITS OWN new candle,
    not whenever any symbol's candle arrives)."""

    def __init__(self, symbol: str, base_timeframe: str, shared_risk_state: RiskState):
        self.symbol = symbol
        self.state = SymbolState(symbol=symbol, candles_by_tf={}, base_timeframe=base_timeframe,
                                  risk_state=shared_risk_state)
        self.production_model = None
        self.last_seen_epoch = None
        self.cycle = 0


async def _evaluate_symbol(rt: _SymbolRuntime, client: DerivClient | None, cfg, timeframes: list[str],
                            base_timeframe: str, primary_horizon_name: str, primary_horizon_bars: int,
                            risk_manager: RiskManager, db_conn, execution_delay_bars: int = 0):
    """Runs one symbol's fetch -> (re)train -> pipeline -> step() cycle and
    returns (decision_or_None, settlement_or_None, candle_epoch_or_None).
    Returns (None, None, None) if there's no new closed candle for this
    symbol yet, or data/model isn't ready -- the caller treats that as
    "nothing to arbitrate for this symbol this round," not an error."""
    symbol = rt.symbol
    if client is not None:
        candles_by_tf = await _fetch_all_timeframes(client, symbol, timeframes, ROLLING_WINDOW_BARS)
    else:
        from data.historical import simulate_ticks, build_candles
        ticks = simulate_ticks(symbol, ROLLING_WINDOW_BARS * 30, seed=int(time.time()))
        candles_by_tf = {tf: build_candles(ticks, tf) for tf in timeframes}

    base_candles = candles_by_tf[base_timeframe]
    if base_candles.empty:
        logger.warning("%s: no candle data returned.", symbol)
        return None, None, None

    latest_epoch = float(base_candles["epoch"].iloc[-1])
    if latest_epoch == rt.last_seen_epoch:
        return None, None, None   # no new closed candle for THIS symbol yet
    rt.last_seen_epoch = latest_epoch
    rt.state.candles_by_tf = candles_by_tf

    if rt.production_model is None or rt.cycle % RETRAIN_EVERY_N_CYCLES == 0:
        new_model = _train_model(base_candles, primary_horizon_name, primary_horizon_bars)
        if new_model is not None:
            rt.production_model = new_model
            register_model(db_conn, rt.production_model, symbol=symbol,
                            training_start_epoch=float(base_candles["epoch"].iloc[0]),
                            training_end_epoch=float(base_candles["epoch"].iloc[-1]))
            logger.info("%s: (re)trained production model %s", symbol, rt.production_model.version_tag)
    if rt.production_model is None:
        logger.warning("%s: no production model available yet.", symbol)
        return None, None, None

    artifacts = build_pipeline_artifacts(candles_by_tf, base_timeframe, primary_horizon_name,
                                          primary_horizon_bars, rt.production_model)
    t = len(artifacts.merged_feats) - 1
    close_prices = base_candles["close"].to_numpy()

    decision, settlement = step(
        symbol, t, artifacts, rt.state, risk_manager, cfg.mode, cfg, close_prices,
        model_versions={"ml": rt.production_model.version_tag}, seed=int(latest_epoch),
        execution_delay_bars=execution_delay_bars,
    )
    rt.cycle += 1
    return decision, settlement, latest_epoch


def _revert_unexecuted_trade(rt: _SymbolRuntime, risk_manager: RiskManager) -> None:
    """Undoes step()'s trade-registration side effects for a symbol whose
    candidate trade was NOT the highest-probability one this round (spec:
    "trades the one with higher probability of winning" implies evaluating
    every symbol but acting on at most one per round). Without this, a
    losing-the-arbitration symbol would sit with a phantom ActiveTrade and
    an incorrectly-incremented open-trade count, blocking it from being
    considered again until a bar index that will never actually settle."""
    if rt.state.active_trade is not None:
        sym = rt.state.active_trade.symbol
        rt.state.risk_state.open_trade_count_by_symbol[sym] = max(
            0, rt.state.risk_state.open_trade_count_by_symbol.get(sym, 0) - 1)
        rt.state.active_trade = None


async def run_live(symbols: list[str] | None = None, timeframes: list[str] | None = None,
                    base_timeframe: str = "1m", primary_horizon_name: str = "h5",
                    primary_horizon_bars: int = 5, poll_interval_seconds: float = 5.0) -> None:
    cfg = load_config("config.yaml")
    symbols = symbols or cfg.symbols
    timeframes = timeframes or [base_timeframe, "5m", "15m"]
    if base_timeframe not in timeframes:
        timeframes = [base_timeframe] + timeframes

    init_db(DB_PATH)
    db_conn = connect(DB_PATH)

    client = build_client_from_config(cfg, logger) if cfg.mode != "research" else None
    if client is not None:
        await client.connect()
        logger.info("Connected to Deriv (mode=%s, account=%s).", cfg.mode, client.account_id)

    execution = _build_execution_adapter(cfg, client)
    decision_logger = DecisionLogger(path=os.environ.get("DECISION_LOG_PATH", "logs/decisions.jsonl"))
    risk_manager = RiskManager(fixed_stake=STAKE,
                                max_daily_loss_fraction=cfg.risk.max_daily_loss_fraction,
                                max_consecutive_losses=cfg.risk.max_consecutive_losses,
                                cooldown_seconds=cfg.risk.cooldown_after_loss_seconds,
                                max_concurrent_trades_per_symbol=cfg.risk.max_concurrent_trades_per_symbol,
                                allow_martingale=ALLOW_MARTINGALE,
                                martingale_factor=MARTINGALE_FACTOR,
                                martingale_level=MARTINGALE_LEVEL)
    if ALLOW_MARTINGALE:
        logger.warning("Martingale staking ENABLED: factor=%.2f, cycle length=%d losses. "
                        "Stake after k consecutive losses = %.2f * %.2f^k, reset to %.2f every %d losses.",
                        MARTINGALE_FACTOR, MARTINGALE_LEVEL, STAKE, MARTINGALE_FACTOR, STAKE, MARTINGALE_LEVEL)

    # ONE shared RiskState across every symbol -- daily-loss and
    # consecutive-loss limits are account-level facts, not per-symbol ones;
    # RiskManager.register_open_trade/record_outcome mutate this object in
    # place, so every symbol's SymbolState.risk_state pointing at the same
    # instance is what makes a halt on one symbol's losses correctly stop
    # new entries on every OTHER symbol too (decision/trade_decision.py's
    # risk gate reads this same shared object).
    shared_risk_state = RiskState(session_start_balance=STARTING_BALANCE, current_balance=STARTING_BALANCE)
    runtimes = {sym: _SymbolRuntime(sym, base_timeframe, shared_risk_state) for sym in symbols}

    logger.info("Starting live loop for %s (mode=%s). Trading the symbol with the highest "
                "selected_expiry_prob_itm each round; all others are evaluated but not acted on. "
                "Polling every %.1fs for new %s candles.", symbols, cfg.mode, poll_interval_seconds, base_timeframe)

    while True:
        try:
            candidates = []   # (prob_itm, consensus_strength, symbol, decision, settlement)
            for sym in symbols:
                try:
                    decision, settlement, epoch = await _evaluate_symbol(
                        runtimes[sym], client, cfg, timeframes, base_timeframe,
                        primary_horizon_name, primary_horizon_bars, risk_manager, db_conn,
                    )
                except Exception:
                    logger.exception("%s: evaluation failed this round; skipping it.", sym)
                    continue

                if decision is None:
                    continue   # no new candle / no model yet for this symbol

                if settlement is not None:
                    logger.info("%s: settled previous trade: won=%s pnl=%.4f", sym, settlement["won"], settlement["pnl"])

                if decision.direction != "NO_TRADE":
                    prob_itm = decision.selected_expiry_prob_itm
                    if prob_itm != prob_itm:   # NaN guard -- never arbitrate on a missing probability
                        prob_itm = 0.0
                    candidates.append((prob_itm, decision.consensus_strength, sym, decision, settlement))
                else:
                    decision_logger.log(decision)
                    # One-line heartbeat even for NO_TRADE: without this, an
                    # idle market produces zero console output and a Railway
                    # log watcher can't tell "quiet because correctly
                    # abstaining" from "stopped working." Full multi-line
                    # blocks are reserved for actual trade candidates below.
                    logger.info("%s: NO_TRADE (consensus=%.3f, uncertainty=%.3f) -- %s",
                                sym, decision.consensus_strength,
                                decision.reason_factors.get("uncertainty_normalized", float("nan")),
                                decision.reason)

            if not candidates:
                await asyncio.sleep(poll_interval_seconds)
                continue

            candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
            winner_prob, winner_consensus, winner_symbol, winner_decision, _ = candidates[0]

            for prob_itm, consensus, sym, decision, _settlement in candidates:
                is_winner = sym == winner_symbol
                decision.reason_factors["cross_symbol_arbitration"] = {
                    "evaluated_symbols": [c[2] for c in candidates],
                    "selected_symbol": winner_symbol,
                    "this_symbol_prob_itm": prob_itm,
                    "winner_prob_itm": winner_prob,
                    "acted_on": is_winner,
                }
                decision_logger.log(decision)
                logger.info("\n" + format_decision_block(decision) +
                            (f"\n[ARBITRATION] winner={winner_symbol} (prob_itm={winner_prob:.3f}) "
                             f"-- {'EXECUTING' if is_winner else 'not acted on, reverting reservation'}"))
                if not is_winner:
                    _revert_unexecuted_trade(runtimes[sym], risk_manager)

            if not isinstance(execution, PaperExecution):
                try:
                    order = await execution.submit(winner_decision)
                    logger.info("Order submitted for %s: contract_id=%s", winner_symbol, order.broker_contract_id)
                except Exception:
                    logger.exception("%s: order submission failed -- NOT retrying automatically (fail-safe), "
                                      "but NOT reverting its ActiveTrade/risk reservation either: the order may "
                                      "have partially gone through. Settlement polling will reconcile this.",
                                      winner_symbol)

        except Exception:
            logger.exception("Live loop iteration failed -- backing off and retrying.")
            await asyncio.sleep(max(poll_interval_seconds, 15.0))
            continue

        await asyncio.sleep(poll_interval_seconds)


def _resolve_symbols() -> list[str] | None:
    """TRADE_SYMBOLS (comma-separated, e.g. "R_10,R_25,R_50,R_75,R_100")
    takes priority; TRADE_SYMBOL (singular) is kept as a backward-compatible
    single-symbol override; if neither is set, run_live() falls back to
    config.yaml's `symbols` list (all five R_ indices by default)."""
    multi = os.environ.get("TRADE_SYMBOLS")
    if multi:
        return [s.strip() for s in multi.split(",") if s.strip()]
    single = os.environ.get("TRADE_SYMBOL")
    if single:
        return [single.strip()]
    return None


if __name__ == "__main__":
    asyncio.run(run_live(
        symbols=_resolve_symbols(),
        timeframes=os.environ.get("TIMEFRAMES", "1m,5m,15m").split(","),
        base_timeframe=os.environ.get("BASE_TIMEFRAME", "1m"),
        poll_interval_seconds=float(os.environ.get("POLL_INTERVAL_SECONDS", "5.0")),
    ))
