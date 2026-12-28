"""
Trend model (spec section 5): EMA relationships, EMA slopes, moving-average
separation, trend persistence, directional movement / ADX, price relative to
trend structure.

Operates on a candle DataFrame with at least an "epoch" and "close" column
(the tick timeframe's build_candles output sets close = price, so this works
unchanged at tick resolution too -- though ADX/true-range features degenerate
to ~0 there since open==high==low==close for a tick "candle"; that's expected,
not a bug, and is noted inline).

Every feature here is a function of close[0..i] (and high/low[0..i] for ADX)
only -- no shift(-k) anywhere, so nothing here can leak future information.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EMA_SPANS = (5, 10, 20, 50, 100)


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Standard Wilder ADX. Degenerates toward NaN/0 when high==low==close
    (tick-resolution pseudo-candles carry no intrabar range)."""
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1 / period, adjust=False).mean().replace(0, np.nan)
    plus_di = 100 * pd.Series(plus_dm, index=high.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return adx, plus_di, minus_di


def build_trend_features(candles: pd.DataFrame, persistence_windows=(10, 20, 50)) -> pd.DataFrame:
    close = candles["close"]
    high = candles.get("high", close)
    low = candles.get("low", close)
    log_close = np.log(close)

    feats = {}

    emas = {span: _ema(log_close, span) for span in EMA_SPANS}
    for span, ema in emas.items():
        feats[f"ema_dist_{span}"] = log_close - ema                 # price relative to this EMA
        feats[f"ema_slope_{span}"] = ema.diff(5)                    # slope over last 5 bars

    # Moving-average separation: how spread apart are fast vs. slow EMAs --
    # a trending market has EMAs fanned out; a ranging one has them tangled.
    spans_sorted = sorted(EMA_SPANS)
    for fast, slow in zip(spans_sorted, spans_sorted[1:]):
        feats[f"ema_sep_{fast}_{slow}"] = emas[fast] - emas[slow]

    # Trend persistence: fraction of the last W bars that moved in the same
    # direction as the overall W-bar trend -- a crude but honest, fully
    # causal measure of "has this trend been clean or choppy."
    direction = np.sign(log_close.diff())
    for w in persistence_windows:
        trend_dir = np.sign(log_close - log_close.shift(w))
        same_dir = (direction == trend_dir).rolling(w).mean()
        feats[f"trend_persistence_{w}"] = same_dir

    adx, plus_di, minus_di = _adx(high, low, close)
    feats["adx"] = adx
    feats["plus_di"] = plus_di
    feats["minus_di"] = minus_di
    feats["di_diff"] = plus_di - minus_di   # signed directional-movement balance

    return pd.DataFrame(feats, index=candles.index)
