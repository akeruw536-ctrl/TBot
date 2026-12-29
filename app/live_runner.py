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

from dataclasses import asdict

from app.config import load_config, require_live_opt_in
from data.storage import (connect_configured, save_runtime_state, load_runtime_state,
                           save_trade, update_trade_result, update_trade_contract_id)
from decision.trade_decision import decide_trade
from engine.pipeline import build_pipeline_artifacts, step, settle_active_trade, PipelineArtifacts
from engine.symbol_state import ActiveTrade, SymbolState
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
# DB_PATH is only the SQLite fallback path now -- connect_configured() (see
# data/storage.py) uses Postgres instead, on Railway's ephemeral filesystem,
# the DATABASE_URL + DB_SCHEMA environment variables, so every restart and
# redeploy doesn't lose the model registry, decision history, and (new)
# in-flight risk/trade state.
DB_PATH = os.environ.get("DB_PATH", "data/live_state.sqlite3")
STAKE = float(os.environ.get("FIXED_STAKE", "1.0"))
# How many symbols may be trading simultaneously, account-wide. Each
# individual symbol is still capped at ONE open trade at a time (config.yaml's
# risk.max_concurrent_trades_per_symbol, enforced by engine/pipeline.py's
# active-trade block) -- this is a SEPARATE, cross-symbol cap: each cycle,
# of the symbols without an already-open trade, the top-N by
# selected_expiry_prob_itm get executed, where N is whatever's left of this
# budget after subtracting trades already open from previous cycles.
MAX_CONCURRENT_OPEN_TRADES = int(os.environ.get("MAX_CONCURRENT_OPEN_TRADES", "3"))
STARTING_BALANCE = float(os.environ.get("ASSUMED_STARTING_BALANCE", "1000.0"))

# Martingale staking, enabled only if BOTH are set to meaningful values
# (factor > 1.0 and level > 0) -- see risk/risk_manager.py's module
# docstring for what this reverses and why. MARTINGALE_LEVEL is the cycle
# length: stake resets to FIXED_STAKE after this many consecutive losses
# without a win, rather than scaling indefinitely.
MARTINGALE_FACTOR = float(os.environ.get("MARTINGALE_FACTOR", "1.0"))
MARTINGALE_LEVEL = int(os.environ.get("MARTINGALE_LEVEL", "0"))
ALLOW_MARTINGALE = MARTINGALE_FACTOR > 1.0 and MARTINGALE_LEVEL > 0

# How many recent raw ticks to fetch each cycle for monte_carlo/tick_level.py's
# tick/second-duration probability model (2026-12-29). 2000 ticks at Deriv's
# ~2s/tick cadence for the R_ family is a little over an hour of history --
# comfortably enough for the regime-matched block-bootstrap pools that
# module draws from (see its min_block_len default).
TICK_HISTORY_COUNT = int(os.environ.get("TICK_HISTORY_COUNT", "2000"))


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
    """Fetches every timeframe CONCURRENTLY (asyncio.gather) instead of one
    at a time. Each request gets its own req_id and is multiplexed over the
    same websocket connection (see DerivClient._pending), so there is no
    reason to pay 3 sequential round trips per symbol when 1 concurrent
    round trip does the same job -- this alone cuts network-bound wall time
    per symbol roughly 3x on a 3-timeframe config."""
    async def _one(tf: str) -> tuple[str, pd.DataFrame]:
        secs = TIMEFRAME_SECONDS[tf]
        candles = await client.get_candle_history(symbol, secs, count)
        return tf, _candles_to_df(candles)

    results = await asyncio.gather(*(_one(tf) for tf in timeframes))
    return dict(results)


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
    returns (decision_or_None, settlement_or_None, candle_epoch_or_None,
    entry_price_or_None). Returns (None, None, None, None) if there's no new
    closed candle for this symbol yet, or data/model isn't ready -- the
    caller treats that as "nothing to arbitrate for this symbol this
    round," not an error. entry_price is just the latest known close (the
    same bar the decision was made on); it's carried back so a winning
    decision can be persisted (save_trade, below) with a real entry price
    without re-fetching anything."""
    symbol = rt.symbol
    t0 = time.monotonic()
    if client is not None:
        # Candles and raw ticks fetched CONCURRENTLY (same reasoning as
        # _fetch_all_timeframes above fetching every timeframe at once) --
        # ticks are an independent request over the same multiplexed
        # websocket connection, so there's no reason to pay a second
        # sequential round trip for them.
        candles_by_tf, (tick_prices, tick_epochs) = await asyncio.gather(
            _fetch_all_timeframes(client, symbol, timeframes, ROLLING_WINDOW_BARS),
            client.get_tick_history(symbol, TICK_HISTORY_COUNT),
        )
    else:
        from data.historical import simulate_ticks, build_candles
        ticks = simulate_ticks(symbol, ROLLING_WINDOW_BARS * 30, seed=int(time.time()))
        candles_by_tf = {tf: build_candles(ticks, tf) for tf in timeframes}
        # Research/offline mode has no live tick stream, but simulate_ticks
        # already generated one to build the candles from -- reuse its tail
        # so the tick-level duration model (monte_carlo/tick_level.py) still
        # gets exercised in research mode instead of silently never running.
        tick_tail = ticks.tail(TICK_HISTORY_COUNT)
        tick_prices = tick_tail["price"].to_numpy().tolist()
        tick_epochs = tick_tail["epoch"].to_numpy().tolist()
    t_fetch = time.monotonic()

    base_candles = candles_by_tf[base_timeframe]
    if base_candles.empty:
        logger.warning("%s: no candle data returned.", symbol)
        return None, None, None, None

    latest_epoch = float(base_candles["epoch"].iloc[-1])
    if latest_epoch == rt.last_seen_epoch:
        return None, None, None, None   # no new closed candle for THIS symbol yet
    rt.last_seen_epoch = latest_epoch
    rt.state.candles_by_tf = candles_by_tf

    # _train_model (feature engineering + sklearn fit) and build_pipeline_
    # artifacts/step (evidence engines, MTF merge, Monte Carlo) are CPU-bound
    # and, left on the event loop thread, block it for however long they
    # take -- during which NOTHING else can run, including DerivClient's own
    # keepalive ping and the websocket library's internal ping/pong
    # handling. A live production incident (2026-12-28) showed exactly this:
    # the Deriv socket dropped with a clean ConnectionClosedError roughly
    # once per symbol-cycle, every single round, because the previous
    # symbol's CPU-bound work had starved the loop past the point Deriv (or
    # our own ping_timeout=60s) considered the connection dead. Running
    # these in a worker thread via asyncio.to_thread keeps the event loop
    # free to service the websocket while they run -- numpy/sklearn release
    # the GIL during their heavy C-level work, so this isn't just moving the
    # blocking elsewhere. Sequential per-symbol processing is unchanged (one
    # to_thread call completes before the next symbol starts), so there is
    # no new concurrent-mutation risk against rt.state/shared_risk_state.
    if rt.production_model is None or rt.cycle % RETRAIN_EVERY_N_CYCLES == 0:
        new_model = await asyncio.to_thread(_train_model, base_candles, primary_horizon_name, primary_horizon_bars)
        if new_model is not None:
            rt.production_model = new_model
            register_model(db_conn, rt.production_model, symbol=symbol,
                            training_start_epoch=float(base_candles["epoch"].iloc[0]),
                            training_end_epoch=float(base_candles["epoch"].iloc[-1]))
            logger.info("%s: (re)trained production model %s", symbol, rt.production_model.version_tag)
    t_train = time.monotonic()
    if rt.production_model is None:
        logger.warning("%s: no production model available yet.", symbol)
        return None, None, None, None

    artifacts = await asyncio.to_thread(build_pipeline_artifacts, candles_by_tf, base_timeframe,
                                         primary_horizon_name, primary_horizon_bars, rt.production_model)
    t = len(artifacts.merged_feats) - 1
    close_prices = base_candles["close"].to_numpy()

    decision, settlement = await asyncio.to_thread(
        step, symbol, t, artifacts, rt.state, risk_manager, cfg.mode, cfg, close_prices,
        model_versions={"ml": rt.production_model.version_tag}, seed=int(latest_epoch),
        execution_delay_bars=execution_delay_bars,
        tick_prices=np.asarray(tick_prices, dtype=float) if tick_prices else None,
        tick_epochs=np.asarray(tick_epochs, dtype=float) if tick_epochs else None,
    )
    rt.cycle += 1
    t_done = time.monotonic()

    # Close out this trade's `trades` row the moment it settles. trade_row_id
    # is None for a trade that was never successfully persisted when it
    # opened (storage hiccup, or a trade already in flight from before this
    # column existed) -- settlement itself must never be skipped or blocked
    # on that, so this is purely a best-effort storage write layered on top.
    if settlement is not None and settlement.get("trade_row_id") is not None:
        try:
            # settlement's own expiry_epoch/exit_price (not rt.state.active_
            # trade, which step() may already have overwritten with a BRAND
            # NEW trade opened on this very call, immediately after settling
            # the old one -- reading state here would silently attribute the
            # new trade's expiry to the one that just closed).
            update_trade_result(db_conn, settlement["trade_row_id"],
                                 exit_epoch=settlement["expiry_epoch"],
                                 exit_price=settlement["exit_price"],
                                 result="WIN" if settlement["won"] else "LOSS")
            db_conn.commit()
        except Exception:
            logger.exception("%s: failed to persist trade settlement to storage (trade_row_id=%s) -- "
                              "in-memory risk/settlement accounting is unaffected.",
                              symbol, settlement["trade_row_id"])

    # Timing visibility: this is what turns "it stalled" into a diagnosis
    # instead of a guess. Logged whenever a symbol's cycle takes longer than
    # the poll interval, which is itself the signal that something is slower
    # than it should be.
    fetch_s, train_s, pipeline_s, total_s = (t_fetch - t0), (t_train - t_fetch), (t_done - t_train), (t_done - t0)
    if total_s > 5.0:
        logger.info("%s: cycle took %.1fs (fetch=%.1fs, train=%.1fs, pipeline=%.1fs)",
                     symbol, total_s, fetch_s, train_s, pipeline_s)
    return decision, settlement, latest_epoch, float(close_prices[-1])


async def _check_fast_settlement(rt: _SymbolRuntime, client: DerivClient | None,
                                  risk_manager: RiskManager, db_conn) -> dict | None:
    """Polls for an expired active_trade on EVERY cycle (every
    poll_interval_seconds, ~5s by default), independent of whether this
    symbol's own 1-minute candle has closed yet.

    WHY THIS EXISTS (2026-12-29, tick/second duration support): _evaluate_
    symbol's full pipeline -- including step()'s own settlement check --
    only re-runs once per NEW CLOSED CANDLE for this symbol (see its
    latest_epoch freshness gate above). That was fine when every trade ran
    at least 1 minute, but a 10-tick or 30-second contract can resolve in
    well under a minute: without this, our internal risk_state/martingale
    accounting for such a trade would lag behind its real outcome by up to
    ~1 minute (however long until the next candle closes), staking the
    NEXT trade -- on this symbol once it's free again, or on ANY other
    symbol sharing the same RiskState -- off a stale win/loss streak. Note
    this is purely about OUR OWN bookkeeping: Deriv itself settles the real
    contract server-side at the correct instant regardless of whether our
    engine has noticed yet.

    Uses engine/pipeline.py's settle_active_trade() -- the exact same
    win/pnl computation step()'s ordinary bar-driven settlement path uses,
    so there's only ever one place that logic lives. Safe to call even when
    nothing has expired (returns None immediately), and safe to call
    alongside step()'s own settlement check: both only ever act while
    state.active_trade is not None, so whichever one clears it first simply
    means the other sees no active trade left to settle -- no double-
    settlement risk."""
    trade = rt.state.active_trade
    if trade is None or time.time() < trade.expiry_epoch:
        return None
    if client is None:
        return None   # research/offline mode has no live price feed to settle against mid-cycle
    if trade.entry_price is None:
        return None   # a trade persisted before entry_price existed -- step()'s own settlement path still covers it
    try:
        prices, _epochs = await client.get_tick_history(rt.symbol, count=1)
    except Exception:
        logger.exception("%s: fast settlement check couldn't fetch the latest tick price this cycle; "
                          "will retry next cycle (step()'s own candle-driven settlement remains a backstop).",
                          rt.symbol)
        return None
    if not prices:
        return None
    settlement = settle_active_trade(rt.state, risk_manager, rt.symbol, trade.entry_price, prices[-1])
    if settlement.get("trade_row_id") is not None:
        try:
            update_trade_result(db_conn, settlement["trade_row_id"],
                                 exit_epoch=time.time(), exit_price=settlement["exit_price"],
                                 result="WIN" if settlement["won"] else "LOSS")
            db_conn.commit()
        except Exception:
            logger.exception("%s: failed to persist fast-path trade settlement to storage (trade_row_id=%s) -- "
                              "in-memory risk/settlement accounting is unaffected.",
                              rt.symbol, settlement["trade_row_id"])
    return settlement


def _select_winners(candidates: list, runtimes: dict, max_concurrent_open_trades: int) -> tuple[list, int]:
    """Of this round's candidates (already sorted best-first by
    (prob_itm, consensus_strength)), picks which ones actually get executed,
    respecting an account-wide concurrency cap: candidates whose symbol
    already carries a settled-but-not-yet-evaluated-this-round active trade
    don't count here (they never become candidates in the first place --
    engine/pipeline.py's active-trade block returns NO_TRADE for them), so
    "already open" is exactly the OTHER symbols' active trades. Returns
    (winners, already_open_count)."""
    candidate_symbols = {c[2] for c in candidates}
    already_open = sum(1 for sym, rt in runtimes.items()
                        if sym not in candidate_symbols and rt.state.active_trade is not None)
    slots_available = max(0, max_concurrent_open_trades - already_open)
    return candidates[:slots_available], already_open


def _persist_runtime_state(db_conn, shared_risk_state: RiskState, runtimes: dict) -> None:
    """Writes the shared RiskState and every symbol's active_trade (or None)
    back to storage every cycle, so a restart/redeploy resumes instead of
    silently forgetting an in-flight trade or resetting daily-loss/
    Martingale counters. Best-effort: a storage hiccup here must not take
    down the trading loop itself (same fail-safe posture as the order-
    submission error handling below)."""
    try:
        save_runtime_state(db_conn, "risk_state", asdict(shared_risk_state))
        for sym, rt in runtimes.items():
            trade = rt.state.active_trade
            save_runtime_state(db_conn, f"active_trade:{sym}", asdict(trade) if trade is not None else None)
        db_conn.commit()
    except Exception:
        logger.exception("Failed to persist runtime state this cycle -- continuing without it "
                          "(a restart before the next successful persist would resume from stale state).")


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

    db_conn = connect_configured(DB_PATH)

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

    # Resume instead of starting blank, if this process has run before and
    # persisted state is available (only possible with a real DATABASE_URL
    # -- Railway's container filesystem is wiped on every restart/redeploy,
    # so the SQLite fallback can't survive this across deploys, only across
    # in-process restarts that happen to reuse the same disk). A restart
    # mid-trade with state thrown away would otherwise silently forget an
    # order it placed moments earlier, or reset daily-loss/Martingale
    # counters exactly when they matter most (after a string of losses).
    saved_risk_state = load_runtime_state(db_conn, "risk_state")
    if saved_risk_state is not None:
        try:
            shared_risk_state = RiskState(**saved_risk_state)
            logger.info("Resumed RiskState from persisted storage: trades_today=%d, "
                        "consecutive_losses=%d, martingale_streak=%d, halted=%s, balance=%.4f",
                        shared_risk_state.trades_today, shared_risk_state.consecutive_losses,
                        shared_risk_state.martingale_streak, shared_risk_state.halted,
                        shared_risk_state.current_balance)
        except TypeError:
            logger.warning("Persisted risk_state didn't match the current RiskState shape "
                            "(likely a code change) -- starting a fresh RiskState instead.")

    runtimes = {sym: _SymbolRuntime(sym, base_timeframe, shared_risk_state) for sym in symbols}
    for sym, rt in runtimes.items():
        saved_trade = load_runtime_state(db_conn, f"active_trade:{sym}")
        if saved_trade is not None:
            try:
                rt.state.active_trade = ActiveTrade(**saved_trade)
                logger.info("%s: resumed in-flight trade from persisted storage (direction=%s, "
                            "expiry_epoch=%.0f).", sym, rt.state.active_trade.direction,
                            rt.state.active_trade.expiry_epoch)
            except TypeError:
                logger.warning("%s: persisted active_trade didn't match the current ActiveTrade "
                                "shape -- ignoring it (this symbol starts free to trade).", sym)

    logger.info("Starting live loop for %s (mode=%s). Up to %d symbols may trade concurrently "
                "(account-wide cap); each round, of the symbols currently free to trade, the "
                "top ones by selected_expiry_prob_itm fill whatever budget remains -- the rest "
                "are evaluated but not acted on. Polling every %.1fs for new %s candles.",
                symbols, cfg.mode, MAX_CONCURRENT_OPEN_TRADES, poll_interval_seconds, base_timeframe)

    while True:
        try:
            candidates = []   # (prob_itm, consensus_strength, symbol, decision, settlement, entry_price)
            for sym in symbols:
                try:
                    fast_settlement = await _check_fast_settlement(runtimes[sym], client, risk_manager, db_conn)
                    if fast_settlement is not None:
                        logger.info("%s: settled previous trade via fast sub-candle poll: won=%s pnl=%.4f",
                                    sym, fast_settlement["won"], fast_settlement["pnl"])
                except Exception:
                    logger.exception("%s: fast settlement poll raised; continuing with normal evaluation "
                                      "(step()'s own candle-driven settlement remains a backstop).", sym)

                try:
                    decision, settlement, epoch, entry_price = await _evaluate_symbol(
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
                    candidates.append((prob_itm, decision.consensus_strength, sym, decision, settlement, entry_price))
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
                # Still persist even on a quiet (all-NO_TRADE) round:
                # settlement of a previously open trade can happen on ANY
                # round, including one where nothing new qualifies to
                # trade, and that cleared active_trade / updated risk_state
                # must not be lost if the process restarts before the next
                # round that does produce a candidate.
                _persist_runtime_state(db_conn, shared_risk_state, runtimes)
                await asyncio.sleep(poll_interval_seconds)
                continue

            candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
            winners, already_open = _select_winners(candidates, runtimes, MAX_CONCURRENT_OPEN_TRADES)
            winner_symbols = {c[2] for c in winners}

            for prob_itm, consensus, sym, decision, _settlement, _entry_price in candidates:
                is_winner = sym in winner_symbols
                decision.reason_factors["cross_symbol_arbitration"] = {
                    "evaluated_symbols": [c[2] for c in candidates],
                    "selected_symbols": sorted(winner_symbols),
                    "already_open_before_this_round": already_open,
                    "max_concurrent_open_trades": MAX_CONCURRENT_OPEN_TRADES,
                    "this_symbol_prob_itm": prob_itm,
                    "acted_on": is_winner,
                }
                decision_logger.log(decision)
                logger.info("\n" + format_decision_block(decision) +
                            (f"\n[ARBITRATION] top {len(winners)}/{len(candidates)} candidates selected "
                             f"({already_open} already open, budget={MAX_CONCURRENT_OPEN_TRADES}) "
                             f"-- {'EXECUTING' if is_winner else 'not acted on, reverting reservation'}"))
                if not is_winner:
                    _revert_unexecuted_trade(runtimes[sym], risk_manager)

            for prob_itm, consensus, sym, winner_decision, _settlement, entry_price in winners:
                # Persist the opened trade BEFORE order submission, so a
                # record exists even if submission then fails (the existing
                # fail-safe below deliberately doesn't revert the ActiveTrade
                # in that case either -- "the order may have partially gone
                # through"). This is the previously-missing writer for the
                # `trades` table: every other table had one, this one never
                # did, so Supabase's trades table stayed permanently empty
                # no matter how many trades Deriv's own reports showed.
                trade_row_id = None
                try:
                    # 2026-12-29: expiry_seconds now comes straight from the
                    # decision's own resolved wall-clock duration
                    # (selected_expiry_seconds, unit-agnostic across
                    # ticks/seconds/minutes) instead of being derived from
                    # selected_expiry_bars * the base timeframe's seconds --
                    # that derivation assumed every trade ran in whole
                    # 1-minute-bar multiples, which is no longer true.
                    expiry_seconds = (int(round(winner_decision.selected_expiry_seconds))
                                       if winner_decision.selected_expiry_seconds else None)
                    active = runtimes[sym].state.active_trade
                    trade_row_id = save_trade(
                        db_conn, symbol=sym, signal_id=None, mode=cfg.mode,
                        direction=winner_decision.direction,
                        entry_epoch=active.entry_epoch if active is not None else winner_decision.epoch,
                        entry_price=entry_price, expiry_seconds=expiry_seconds,
                        direction_probability=winner_decision.consensus_strength,
                        entry_quality=winner_decision.entry_quality_score,
                        regime_label=winner_decision.regime_label,
                        monte_carlo_probability=winner_decision.selected_expiry_prob_itm,
                        contract_id=None,
                    )
                    db_conn.commit()
                    if active is not None:
                        active.trade_row_id = trade_row_id
                except Exception:
                    logger.exception("%s: failed to persist opened trade to storage -- continuing "
                                      "(in-memory trade tracking and risk accounting are unaffected; "
                                      "this trade just won't have a trades-table row to settle later).",
                                      sym)

                if not isinstance(execution, PaperExecution):
                    try:
                        order = await execution.submit(winner_decision)
                        logger.info("Order submitted for %s: contract_id=%s", sym, order.broker_contract_id)
                        if trade_row_id is not None:
                            try:
                                update_trade_contract_id(db_conn, trade_row_id, order.broker_contract_id)
                                db_conn.commit()
                            except Exception:
                                logger.exception("%s: failed to record contract_id on trade row %s",
                                                  sym, trade_row_id)
                    except Exception:
                        logger.exception("%s: order submission failed -- NOT retrying automatically (fail-safe), "
                                          "but NOT reverting its ActiveTrade/risk reservation either: the order may "
                                          "have partially gone through. Settlement polling will reconcile this.",
                                          sym)

            _persist_runtime_state(db_conn, shared_risk_state, runtimes)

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
