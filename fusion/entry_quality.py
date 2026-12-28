"""
Entry Quality Model + Late-Entry/Exhaustion Detector (spec sections 17-18).

A correct DIRECTION is necessary but not sufficient: entering right after a
move has already extended (a late, exhausted entry) is a materially worse
trade than entering at the start of the same move, even though a pure
direction classifier can't tell the two apart on accuracy alone. This module
scores HOW GOOD right now is to act on a given direction, independent of
whether the direction itself is correct -- a good direction with a poor
entry-quality score should still become NO_TRADE downstream (spec section
18: "direction alone is insufficient").

Every input is an already-computed, already-causal feature (features/
momentum.py, features/patterns.py, features/volatility.py); this module
only recombines them into a single current-bar score and introduces no new
temporal dependency, so it carries no look-ahead risk of its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe(feats: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    return feats[col].fillna(default) if col in feats.columns else pd.Series(default, index=feats.index)


def score_entry_quality(feats: pd.DataFrame, proposed_direction: pd.Series) -> pd.DataFrame:
    """proposed_direction: a Series of {-1, 0, +1} (PUT/NONE/CALL) -- this
    module needs to know which direction is being proposed, because
    "overbought" is a bad entry for a fresh CALL but is exactly confirming
    evidence for a PUT, and vice versa.
    Returns entry_quality_score (0..1, higher = better entry) and
    late_entry_flag (1 = this looks like a late/exhausted entry for the
    proposed direction)."""
    direction = proposed_direction.fillna(0).to_numpy()

    rsi = _safe(feats, "rsi_20", default=50.0)
    # RSI extension in the direction of the PROPOSED trade is exhaustion,
    # not confirmation: a fresh CALL when RSI is already pinned near 100 is
    # a late entry on an already-extended move.
    rsi_extension_for_call = np.clip((rsi.to_numpy() - 70.0) / 30.0, 0, 1)
    rsi_extension_for_put = np.clip((30.0 - rsi.to_numpy()) / 30.0, 0, 1)
    rsi_extension = np.where(direction > 0, rsi_extension_for_call,
                              np.where(direction < 0, rsi_extension_for_put, 0.0))

    momentum_accel = _safe(feats, "momentum_accel_5").to_numpy()
    # Decelerating momentum in the proposed direction (accel sign opposes
    # direction) is a classic exhaustion signature.
    decelerating = np.where(direction > 0, np.clip(-momentum_accel, 0, None),
                             np.where(direction < 0, np.clip(momentum_accel, 0, None), 0.0))
    # Normalize by a TRAILING rolling scale, never a whole-series mean -- a
    # flat `.mean()` over the entire array would let an early row's score
    # depend on every later row's momentum_accel, which is look-ahead.
    rolling_scale = pd.Series(np.abs(momentum_accel), index=feats.index).rolling(
        100, min_periods=20).mean().to_numpy()
    decel_score = np.clip(decelerating / (rolling_scale + 1e-9), 0, 1)
    decel_score = np.nan_to_num(decel_score, nan=0.0)

    exhaustion_score = _safe(feats, "exhaustion_score").to_numpy()
    continuation_score = _safe(feats, "continuation_score").to_numpy()

    # Chasing a volatility spike that already happened is a worse entry than
    # catching the start of an expansion.
    vol_expansion = _safe(feats, "vol_expansion_ratio", default=1.0).to_numpy()
    chasing_vol = np.clip((vol_expansion - 1.5) / 1.5, 0, 1)

    # Rejection AT the extreme the trade needs price to continue past is bad:
    # a CALL proposed right where price just got rejected at a high is a
    # worse entry than one proposed mid-range.
    rejection_against_call = _safe(feats, "rejection_at_high").to_numpy()
    rejection_against_put = _safe(feats, "rejection_at_low").to_numpy()
    rejection_against = np.where(direction > 0, rejection_against_call,
                                  np.where(direction < 0, rejection_against_put, 0.0))

    penalty = (0.30 * rsi_extension + 0.25 * np.clip(decel_score, 0, 1)
               + 0.20 * np.clip(exhaustion_score, 0, 1) + 0.15 * chasing_vol + 0.10 * rejection_against)
    quality = np.clip(1.0 - penalty, 0.0, 1.0)
    quality = np.where(direction == 0, np.nan, quality)  # no direction proposed -> entry quality is moot

    late_entry_flag = ((penalty > 0.5) & (direction != 0)).astype(float)
    late_entry_flag = np.where(direction == 0, np.nan, late_entry_flag)

    return pd.DataFrame({
        "entry_quality_score": quality,
        "late_entry_flag": late_entry_flag,
        "entry_penalty_rsi_extension": rsi_extension,
        "entry_penalty_chasing_vol": chasing_vol,
    }, index=feats.index)
