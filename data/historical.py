"""
Deriv historical tick data acquisition.

Talks to Deriv's public, unauthenticated ticks_history WebSocket endpoint --
no app_id, no API token needed for market data (only authenticated actions
like placing a contract need the token; see execution/deriv_api.py). This
means every function in this module is safe to run in a read-only research
context with zero account risk.

The pagination logic here is carried over verbatim from the earlier
deriv_signal_scanner.py project (tested against live Deriv data): a single
ticks_history request can silently return far fewer ticks than asked for,
with no truncation flag, so this pages backwards in time using `end` =
(earliest epoch seen so far - 1) until the target count is reached or no
further progress is made.
"""

from __future__ import annotations

import asyncio
import json
import sys

import numpy as np
import pandas as pd

# As of this project's most recent live test, this is Deriv's documented
# public market-data WebSocket gateway. If this ever starts failing outright
# (not just a sandbox network-policy block), check https://developers.deriv.com/docs/
# -- Deriv has retired/renamed this endpoint before.
DERIV_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"

VOLATILITY_MAP = {"10": 0.10, "25": 0.25, "50": 0.50, "75": 0.75, "100": 1.0}


def _raise_if_api_error(response: dict, context: str) -> None:
    if "error" in response:
        raise RuntimeError(f"Deriv API error {context}: {response['error'].get('message', response['error'])}")
    if "errors" in response:
        msgs = "; ".join(f"{e.get('code', '?')}: {e.get('message', e)}" for e in response["errors"])
        raise RuntimeError(f"Deriv API error {context}: {msgs}")


async def _fetch_ticks_batch(ws, symbol: str, count: int, end) -> dict:
    request = {"ticks_history": symbol, "count": count, "end": end, "style": "ticks"}
    await ws.send(json.dumps(request))
    response = json.loads(await ws.recv())
    _raise_if_api_error(response, f"fetching ticks for {symbol}")
    if "history" not in response:
        raise RuntimeError(
            f"Unexpected ticks_history response for {symbol}: no 'error'/'errors' key, "
            f"but also no 'history' key. Raw response: {response}"
        )
    return response["history"]


async def fetch_ticks_async(symbol: str, count: int, max_requests: int = 200) -> pd.DataFrame:
    import websockets

    epochs: dict[int, float] = {}
    end: object = "latest"

    async with websockets.connect(DERIV_WS_URL, open_timeout=15) as ws:
        for _ in range(max_requests):
            remaining = count - len(epochs)
            if remaining <= 0:
                break
            history = await _fetch_ticks_batch(ws, symbol, remaining, end)
            batch_times = history.get("times", [])
            batch_prices = history.get("prices", [])
            if not batch_times:
                break
            new_count_before = len(epochs)
            for t, p in zip(batch_times, batch_prices):
                epochs[int(t)] = float(p)
            if len(epochs) == new_count_before:
                break
            end = min(batch_times) - 1

    if not epochs:
        raise RuntimeError(f"No ticks returned for {symbol} after pagination attempts")

    sorted_items = sorted(epochs.items())
    times, prices = zip(*sorted_items)
    df = pd.DataFrame({"epoch": times, "price": [float(p) for p in prices]})
    df["time"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
    if len(df) < count:
        print(f"  [{symbol}] note: requested {count} ticks, got {len(df)} after "
              f"pagination (server/history limit reached)", file=sys.stderr)
    return df


async def fetch_pip_async(symbol: str) -> float:
    import websockets

    async with websockets.connect(DERIV_WS_URL, open_timeout=15) as ws:
        await ws.send(json.dumps({"active_symbols": "brief"}))
        response = json.loads(await ws.recv())
        _raise_if_api_error(response, "fetching active_symbols")
        symbols_list = response.get("active_symbols", [])
        if not symbols_list:
            raise RuntimeError(f"active_symbols had no list and no error. Raw: {response}")
        for s in symbols_list:
            if s.get("underlying_symbol") == symbol:
                return float(s["pip_size"])
    raise ValueError(f"Symbol {symbol} not found in active_symbols")


def fetch_ticks(symbol: str, count: int) -> pd.DataFrame:
    return asyncio.run(fetch_ticks_async(symbol, count))


def fetch_pip(symbol: str) -> float:
    return asyncio.run(fetch_pip_async(symbol))


def _vol_key(symbol: str) -> str:
    digits = "".join(ch for ch in symbol if ch.isdigit())
    return digits if digits in VOLATILITY_MAP else "100"


def _stable_symbol_offset(symbol: str) -> int:
    """A per-symbol RNG seed offset that is actually stable across process
    launches -- unlike Python's built-in hash(), which has been randomized
    per-process for str since Python 3.3 (PYTHONHASHSEED) specifically to
    prevent it from being relied on this way. simulate_ticks() used
    hash(symbol) % 10_000 here, which silently meant its documented
    reproducibility (same seed -> same synthetic data) only ever held
    WITHIN one process -- restart the interpreter (a new pytest run, a new
    shell, Railway redeploying the research/paper worker) and the exact same
    seed produced a DIFFERENT tick series, because hash("R_10") itself
    differs every launch.

    Found 2026-12-29 while chasing an intermittently-failing test
    (test_active_trade_blocking_structurally_prevents_overlap) that a fixed
    seed=3 should have made fully deterministic: bisecting confirmed
    PYTHONHASHSEED alone (not sklearn, not any other RNG) explained every
    run-to-run difference -- n_trades for the exact same call ranged from 5
    to 62 across five different hash seeds, and was perfectly reproducible
    across repeated process launches once PYTHONHASHSEED was held fixed.
    This is a real, pre-existing reproducibility gap in offline/research
    backtests (unrelated to live trading, which uses real Deriv data, never
    this function) -- zlib.crc32 is a plain deterministic checksum with no
    such per-process randomization, so it replaces hash() here."""
    import zlib
    return zlib.crc32(symbol.encode("utf-8")) % 10_000


def simulate_ticks(symbol: str, count: int, seed: int = 42) -> pd.DataFrame:
    """Synthetic fixed-volatility random walk approximating Deriv's published
    generation process, for offline pipeline testing without network access.
    NOT a claim this matches real Deriv feeds exactly -- it exists purely to
    exercise the rest of the pipeline end-to-end before/without live data."""
    rng = np.random.default_rng(seed + _stable_symbol_offset(symbol))
    vol = VOLATILITY_MAP[_vol_key(symbol)]
    # Deriv quotes ticks roughly every 2 seconds for the R_ family.
    dt = 2.0
    log_returns = rng.normal(0, vol * np.sqrt(dt) / 100.0, size=count)
    log_price = np.cumsum(log_returns) + np.log(1000.0)
    price = np.exp(log_price)
    epoch0 = 1_700_000_000
    epoch = epoch0 + np.arange(count) * dt
    df = pd.DataFrame({"epoch": epoch, "price": price})
    df["time"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
    return df


# --------------------------------------------------------------------------
# Multi-timeframe candle construction
#
# Deriv ticks arrive at an irregular (roughly ~2s) cadence, not a fixed
# 1/second -- candles are built by resampling on WALL-CLOCK time bins, not
# by grouping a fixed number of ticks (which would make candle width vary
# with how fast the market happened to tick that day).
# --------------------------------------------------------------------------

TIMEFRAME_SECONDS = {
    "1m": 60, "2m": 120, "5m": 300, "15m": 900, "30m": 1800,
}


def build_candles(tick_df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample a tick DataFrame (epoch, price, time) into OHLC candles for
    the given timeframe. "tick" is a no-op passthrough (features operate
    directly on ticks at that resolution)."""
    if timeframe == "tick":
        out = tick_df.copy()
        out["open"] = out["price"]
        out["high"] = out["price"]
        out["low"] = out["price"]
        out["close"] = out["price"]
        return out

    if timeframe not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unknown timeframe {timeframe!r}; expected one of "
                          f"{['tick'] + list(TIMEFRAME_SECONDS)}")

    secs = TIMEFRAME_SECONDS[timeframe]
    s = tick_df.set_index(pd.DatetimeIndex(tick_df["time"]))["price"]
    ohlc = s.resample(f"{secs}s", label="right", closed="right").ohlc()
    ohlc = ohlc.dropna(how="all")
    # NOT ohlc.index.view("int64") // 10**9 -- pandas can store a
    # DatetimeIndex at second, microsecond, or nanosecond resolution
    # depending on version/environment, and that division silently assumes
    # nanoseconds (this exact bug, with this exact fix, was already found
    # once in this project's Pocket Option scanner). This computation is
    # resolution-agnostic.
    ohlc["epoch"] = (ohlc.index - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)
    ohlc["time"] = ohlc.index
    ohlc["price"] = ohlc["close"]  # so downstream code that expects "price" still works
    return ohlc.reset_index(drop=True)[["epoch", "time", "open", "high", "low", "close", "price"]]
