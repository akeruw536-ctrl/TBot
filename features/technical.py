"""
Thin orchestrator: runs every per-timeframe feature module (structure,
trend, momentum, volatility, patterns) over one candle DataFrame and
concatenates the result into a single feature table aligned to that
timeframe's epoch index. multi_timeframe.py then merges several of these
(one per timeframe) onto a common base timeframe.
"""

from __future__ import annotations

import pandas as pd

from features.momentum import build_momentum_features
from features.patterns import build_pattern_features
from features.structure import build_structure_features
from features.trend import build_trend_features
from features.volatility import build_volatility_features

FEATURE_VERSION = "v1"


def build_all_features(candles: pd.DataFrame) -> pd.DataFrame:
    parts = [
        build_structure_features(candles),
        build_trend_features(candles),
        build_momentum_features(candles),
        build_volatility_features(candles),
        build_pattern_features(candles),
    ]
    out = pd.concat(parts, axis=1)

    # Sparse *_event columns are NaN on every bar where that specific event
    # (e.g. a swing-high confirmation) did not occur -- that's a true "no
    # event", not missing data, so it's filled with 0 rather than being
    # allowed to fail the "all features valid" row gate used everywhere
    # downstream. This is purely a fill of a well-defined "nothing happened"
    # state; it never substitutes a future value for an unknown one.
    event_cols = [c for c in out.columns if c.endswith("_event")]
    out[event_cols] = out[event_cols].fillna(0.0)

    out.insert(0, "epoch", candles["epoch"].to_numpy())
    return out
