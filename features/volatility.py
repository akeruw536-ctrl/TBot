"""
Volatility model (spec section 7): ATR, realized volatility, rolling std,
volatility percentile, short/medium-term volatility, expansion/contraction,
range expansion/compression, abnormal-volatility detection.

Percentile/z-score features use an EXPANDING-then-rolling percentile rank
(rank within the trailing window only), never the full-series percentile --
ranking against the whole series (including future data) would be a
textbook look-ahead leak in exactly the way spec section 49 forbids.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def _rolling_percentile_rank(s: pd.Series, window: int) -> pd.Series:
    """Rank of the CURRENT value within the trailing `window` values only
    (inclusive of itself), as a 0..1 percentile. Pure trailing-window rank,
    so it never references a value from after the current row."""
    def _rank_last(x):
        return (x <= x[-1]).mean()
    return s.rolling(window).apply(_rank_last, raw=True)


def build_volatility_features(
    candles: pd.DataFrame,
    windows=(10, 20, 50, 100),
    atr_periods=(14, 28),
    percentile_window: int = 200,
) -> pd.DataFrame:
    close = candles["close"]
    high = candles.get("high", close)
    low = candles.get("low", close)
    log_close = np.log(close)
    ret = log_close.diff()

    feats = {}

    for w in windows:
        realized_vol = ret.rolling(w).std()
        feats[f"realized_vol_{w}"] = realized_vol
        # abnormal-volatility detector: z-scored against its OWN trailing
        # history, not a global constant -- so "abnormal" is regime-relative.
        vol_mean = realized_vol.rolling(percentile_window).mean()
        vol_std = realized_vol.rolling(percentile_window).std().replace(0, np.nan)
        feats[f"vol_zscore_{w}"] = (realized_vol - vol_mean) / vol_std

    for p in atr_periods:
        atr = _atr(high, low, close, p)
        feats[f"atr_{p}"] = atr
        feats[f"atr_pct_{p}"] = atr / close   # ATR relative to price level, comparable across symbols

    # Short vs. medium-term volatility ratio: >1 means volatility recently
    # expanded relative to its own medium-term baseline.
    short_vol = ret.rolling(windows[0]).std()
    medium_vol = ret.rolling(windows[-2] if len(windows) > 1 else windows[-1]).std().replace(0, np.nan)
    feats["vol_expansion_ratio"] = short_vol / medium_vol

    # Range expansion/compression: current bar's true range vs. its own
    # trailing average true range.
    tr = pd.concat([
        high - low, (high - close.shift()).abs(), (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    avg_tr = tr.rolling(20).mean().replace(0, np.nan)
    feats["range_vs_avg"] = tr / avg_tr

    # Volatility percentile within a trailing window -- "is current
    # volatility high or low relative to its own recent history", fully
    # causal (see _rolling_percentile_rank docstring).
    # NOTE: no bfill/ffill here -- backfilling the warm-up NaNs would pull
    # values from LATER rows backward into earlier ones, which is exactly
    # the kind of look-ahead leak section 49 forbids. Leave warm-up as NaN,
    # same as every other rolling feature in this module.
    main_vol = ret.rolling(windows[0]).std()
    feats["vol_percentile"] = _rolling_percentile_rank(main_vol, percentile_window)

    return pd.DataFrame(feats, index=candles.index)
