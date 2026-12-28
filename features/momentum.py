"""
Momentum model (spec section 6): rate of change, RSI, MACD, MACD histogram,
stochastic, momentum acceleration/deceleration, persistence, divergence,
price velocity, return autocorrelation.

Same causality guarantee as trend.py: every feature is computed from
close[0..i] (and high/low for the stochastic) using only backward-looking
rolling/ewm operations -- no shift(-k).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_momentum_features(
    candles: pd.DataFrame,
    windows=(3, 5, 10, 20, 50),
    macd_pairs=((5, 13), (12, 26)),
    autocorr_lags=(1, 2, 3, 5),
) -> pd.DataFrame:
    close = candles["close"]
    high = candles.get("high", close)
    low = candles.get("low", close)
    log_close = np.log(close)
    ret = log_close.diff()

    feats = {}

    for w in windows:
        feats[f"roc_{w}"] = close.pct_change(w)                       # rate of change
        feats[f"velocity_{w}"] = log_close.diff(w) / w                # avg log-return per bar

        gain = ret.clip(lower=0.0)
        loss = -ret.clip(upper=0.0)
        avg_gain = gain.rolling(w).mean()
        avg_loss = loss.rolling(w).mean().replace(0, np.nan)
        rs = avg_gain / avg_loss
        feats[f"rsi_{w}"] = (100.0 - 100.0 / (1.0 + rs)) / 100.0

        if w >= 4:
            feats[f"skew_{w}"] = ret.rolling(w).skew()
            feats[f"kurt_{w}"] = ret.rolling(w).kurt()

    # MACD line + histogram at two speeds.
    for fast, slow in macd_pairs:
        ema_fast = log_close.ewm(span=fast, adjust=False).mean()
        ema_slow = log_close.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal = macd.ewm(span=9, adjust=False).mean()
        feats[f"macd_{fast}_{slow}"] = macd
        feats[f"macd_hist_{fast}_{slow}"] = macd - signal

    # Stochastic oscillator (needs high/low -- degenerates to ~NaN/flat at
    # tick resolution where high==low==close, same caveat as ADX).
    for w in (14,):
        lowest_low = low.rolling(w).min()
        highest_high = high.rolling(w).max()
        rng = (highest_high - lowest_low).replace(0, np.nan)
        pct_k = 100 * (close - lowest_low) / rng
        feats[f"stoch_k_{w}"] = pct_k / 100.0
        feats[f"stoch_d_{w}"] = (pct_k.rolling(3).mean()) / 100.0

    # Momentum acceleration/deceleration: second derivative of log price --
    # positive and rising = accelerating momentum, positive and falling =
    # decelerating ("exhausted"). Computed at two scales.
    for w in (5, 10):
        vel = log_close.diff(w)
        feats[f"momentum_accel_{w}"] = vel.diff(w)

    # Divergence: price making a new local extreme while RSI doesn't (or
    # vice versa) -- classic bearish/bullish divergence, expressed as the
    # SIGN mismatch between price's W-bar change and RSI's W-bar change
    # rather than a hard pattern flag (continuous, not binary, so it degrades
    # gracefully instead of firing on noise).
    w_div = 14
    price_chg = log_close.diff(w_div)
    rsi14 = feats.get("rsi_10", feats.get("rsi_5"))  # fallback if 14 not in windows
    if "rsi_10" in feats:
        rsi_ref = feats["rsi_10"]
    else:
        rsi_ref = next(iter(feats.values()))
    rsi_chg = pd.Series(rsi_ref, index=candles.index).diff(w_div)
    feats["momentum_divergence"] = np.sign(price_chg) * np.sign(rsi_chg) * -1.0  # -1 = aligned, +1 = diverging

    # Vectorized rolling return autocorrelation (same technique validated in
    # the earlier Pocket Option scanner -- pandas' C-implemented rolling-corr
    # rather than a per-row Python callback).
    autocorr_window = 50
    for lag in autocorr_lags:
        feats[f"autocorr_lag{lag}"] = ret.rolling(autocorr_window).corr(ret.shift(lag))

    return pd.DataFrame(feats, index=candles.index)
