"""
Regime detector: raw, per-regime evidence scores computed from the already-
causal feature set (features/technical.py). Every input here is itself a
causal feature, so nothing in this module can introduce look-ahead on its
own -- it only recombines already-safe signals.

HONEST LIMITATION (spec section 55): this is a RULE-BASED heuristic scorer,
not yet a trained classifier. It exists to (a) give the rest of the engine
something to work with in phase order, and (b) generate labeled regime
history that a future learned classifier can be trained and compared
against. Its own usefulness -- whether "TREND_UP" as scored here actually
precedes upward continuation more than chance -- is itself something to
measure in the statistical/backtesting phases, not assume. Section 12 lists
a dedicated regime classifier among the recommended ML models specifically
so this heuristic can eventually be replaced or ensembled with a learned one
once there's a labeled history to train it on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REGIMES = (
    "TREND_UP", "TREND_DOWN", "RANGE", "BREAKOUT", "BREAKOUT_FAILURE",
    "HIGH_VOLATILITY", "LOW_VOLATILITY", "COMPRESSION", "EXPANSION",
    "REVERSAL", "TRANSITION",
)


def _sigmoid(x: pd.Series) -> pd.Series:
    return 1.0 / (1.0 + np.exp(-x.clip(-30, 30)))


def _safe(feats: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in feats.columns:
        return feats[col].fillna(default)
    return pd.Series(default, index=feats.index)


def compute_regime_scores(feats: pd.DataFrame) -> pd.DataFrame:
    """feats: output of features.technical.build_all_features (single
    timeframe). Returns one un-normalized evidence score per regime per row
    -- classifier.py turns these into a probability distribution."""
    adx = _safe(feats, "adx") / 100.0
    di_diff = _safe(feats, "di_diff") / 100.0
    structure_state = _safe(feats, "structure_state")
    consolidation = _safe(feats, "consolidation_score_20")
    vol_zscore = _safe(feats, "vol_zscore_20")
    range_width = _safe(feats, "range_width_20")

    breakout_recent = (_safe(feats, "breakout_up").rolling(3, min_periods=1).max()
                        + _safe(feats, "breakout_down").rolling(3, min_periods=1).max()).clip(upper=1.0)
    breakout_fail_recent = (_safe(feats, "breakout_failure_up").rolling(5, min_periods=1).max()
                             + _safe(feats, "breakout_failure_down").rolling(5, min_periods=1).max()).clip(upper=1.0)
    choch_recent = (_safe(feats, "change_of_character_up").rolling(5, min_periods=1).max()
                    + _safe(feats, "change_of_character_down").rolling(5, min_periods=1).max()).clip(upper=1.0)
    rejection_recent = (_safe(feats, "rejection_at_high").rolling(5, min_periods=1).max()
                         + _safe(feats, "rejection_at_low").rolling(5, min_periods=1).max()).clip(upper=1.0)

    expansion = _safe(feats, "expansion_candle", default=1.0)
    compression = _safe(feats, "compression_candle", default=1.0)
    vol_expansion_ratio = _safe(feats, "vol_expansion_ratio", default=1.0)

    scores = pd.DataFrame(index=feats.index)
    scores["TREND_UP"] = adx.clip(lower=0) * di_diff.clip(lower=0) * 10 + (structure_state > 0).astype(float)
    scores["TREND_DOWN"] = adx.clip(lower=0) * (-di_diff).clip(lower=0) * 10 + (structure_state < 0).astype(float)
    scores["RANGE"] = (1.0 - adx.clip(0, 1)) * (0.5 + 0.5 * consolidation.clip(0, 1))
    scores["BREAKOUT"] = breakout_recent * (1.0 - breakout_fail_recent)
    scores["BREAKOUT_FAILURE"] = breakout_fail_recent
    scores["HIGH_VOLATILITY"] = _sigmoid(vol_zscore)
    scores["LOW_VOLATILITY"] = _sigmoid(-vol_zscore)
    scores["COMPRESSION"] = _sigmoid((compression - 1.0)) * (1.0 / (1.0 + range_width.clip(lower=0) * 5))
    scores["EXPANSION"] = _sigmoid((expansion - 1.0)) * _sigmoid(vol_expansion_ratio - 1.0)
    scores["REVERSAL"] = choch_recent * 0.6 + rejection_recent * 0.4
    scores["TRANSITION"] = 0.15  # flat prior so nothing ever gets exactly 0 probability

    return scores.clip(lower=0.0)
