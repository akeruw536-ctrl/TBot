"""
Price-action / pattern engine (spec section 8).

Per the spec's own instruction: "Do NOT assume a textbook pattern is
predictive... every pattern must be evaluated statistically against
historical outcomes." This module only DETECTS patterns as continuous,
causal flags/scores -- it does NOT claim any of them predict direction.
That evaluation happens later, in the statistical pattern engine
(models/statistical.py) and in backtesting, where each pattern's actual
historical forward-return distribution is measured before it's allowed to
influence the fused signal. Baking an assumed predictive weight in here
would be exactly the leakage-by-assumption the spec warns against.

Patterns are most meaningful at candle resolution (1m+); at the "tick"
timeframe open==high==low==close so every body/wick ratio here is
degenerate (0 or NaN) -- expected, not a bug.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_pattern_features(candles: pd.DataFrame) -> pd.DataFrame:
    o = candles.get("open", candles["close"])
    h = candles.get("high", candles["close"])
    l = candles.get("low", candles["close"])
    c = candles["close"]

    body = (c - o)
    abs_body = body.abs()
    rng = (h - l).replace(0, np.nan)
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l

    feats = {}
    feats["body_frac"] = abs_body / rng
    feats["upper_wick_frac"] = upper_wick / rng
    feats["lower_wick_frac"] = lower_wick / rng
    feats["bullish"] = (c > o).astype(float)

    # Engulfing: current body fully contains the previous body, opposite direction.
    prev_o, prev_c = o.shift(1), c.shift(1)
    bullish_engulf = (c > o) & (prev_c < prev_o) & (c >= prev_o) & (o <= prev_c)
    bearish_engulf = (c < o) & (prev_c > prev_o) & (c <= prev_o) & (o >= prev_c)
    feats["bullish_engulfing"] = bullish_engulf.astype(float)
    feats["bearish_engulfing"] = bearish_engulf.astype(float)

    # Rejection / long-wick candles: wick at least 2x the body, on one side.
    feats["upper_wick_rejection"] = ((upper_wick > 2 * abs_body) & (abs_body > 0)).astype(float)
    feats["lower_wick_rejection"] = ((lower_wick > 2 * abs_body) & (abs_body > 0)).astype(float)

    # Inside bar: current range fully inside previous range (compression/indecision).
    feats["inside_bar"] = ((h <= h.shift(1)) & (l >= l.shift(1))).astype(float)

    # Expansion candle: range well above its own trailing average (impulsive move).
    avg_rng = rng.rolling(20).mean().replace(0, np.nan)
    feats["expansion_candle"] = (rng / avg_rng)
    feats["compression_candle"] = (avg_rng / rng.replace(0, np.nan))

    # Continuation vs. exhaustion proxy: body direction agrees/disagrees with
    # the trailing 5-bar direction, scaled by relative size (a big bar WITH
    # the trend reads as continuation; a big bar AGAINST a mature move reads
    # as exhaustion) -- continuous score, not a hard label, per the spec's
    # instruction not to assume a textbook pattern is predictive outright.
    trail_dir = np.sign(c.shift(1) - c.shift(6))
    this_dir = np.sign(body)
    size_score = (abs_body / avg_rng.replace(0, np.nan)).clip(upper=3)
    feats["continuation_score"] = np.where(this_dir == trail_dir, size_score, 0.0)
    feats["exhaustion_score"] = np.where(this_dir != trail_dir, size_score, 0.0)

    return pd.DataFrame(feats, index=candles.index)
