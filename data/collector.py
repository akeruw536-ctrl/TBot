"""
Data collection orchestrator: pulls tick history for every configured
symbol and builds the configured multi-timeframe candle sets.

This is the only module that should call historical.fetch_ticks /
historical.simulate_ticks directly -- everything downstream (features,
regime, models) consumes the dict this returns, so swapping the data
source (live vs simulate, or later a different venue) never touches
feature/model code.
"""

from __future__ import annotations

import sys

import pandas as pd

from data.historical import build_candles, fetch_ticks, simulate_ticks


def collect_symbol(symbol: str, timeframes: list[str], tick_count: int,
                    simulate: bool = False) -> dict[str, pd.DataFrame]:
    """Returns {timeframe: candle_df} for one symbol, "tick" included."""
    if simulate:
        ticks = simulate_ticks(symbol, tick_count)
    else:
        ticks = fetch_ticks(symbol, tick_count)

    out = {}
    for tf in timeframes:
        out[tf] = build_candles(ticks, tf)
    return out


def collect_all(symbols: list[str], timeframes: list[str], tick_count: int,
                 simulate: bool = False) -> dict[str, dict[str, pd.DataFrame]]:
    """Returns {symbol: {timeframe: candle_df}} for every configured symbol.

    Each symbol gets its OWN fetch and its OWN candle set -- per the spec's
    explicit requirement that one model/distribution must never be assumed
    to transfer across R_ symbols just because they share a mechanism.
    """
    result = {}
    for sym in symbols:
        print(f"[collector] {sym}: fetching {tick_count} ticks "
              f"({'simulated' if simulate else 'live'}) ...", file=sys.stderr)
        try:
            result[sym] = collect_symbol(sym, timeframes, tick_count, simulate=simulate)
        except Exception as exc:  # noqa: BLE001 -- report and continue with other symbols
            print(f"[collector] {sym}: FAILED -- {exc}", file=sys.stderr)
            continue
        sizes = {tf: len(df) for tf, df in result[sym].items()}
        print(f"[collector] {sym}: candle counts -> {sizes}", file=sys.stderr)
    return result
