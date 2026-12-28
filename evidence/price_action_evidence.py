"""Price-Action Evidence Engine (spec section 6E). Combines several
empirically-calibrated patterns (models/pattern_calibration.py) -- never a
hardcoded "engulfing means bullish" rule. On any given row, only the
patterns that are ACTUALLY ACTIVE right now (pattern_active == 1) contribute;
a pattern that never fires on this bar contributes nothing, so this engine's
reading reflects only what's actually observable right now, not a running
residue from an earlier bar."""

from __future__ import annotations

import numpy as np
import pandas as pd

from models.pattern_calibration import causal_pattern_calibration

CANDIDATE_PATTERN_COLS = [
    "bullish_engulfing", "bearish_engulfing", "rejection_at_high", "rejection_at_low",
    "inside_bar", "upper_wick_rejection", "lower_wick_rejection",
]


def build_price_action_evidence(feats: pd.DataFrame, label: pd.Series,
                                 pattern_cols: list[str] | None = None,
                                 refit_every: int = 200, min_history: int = 500) -> pd.DataFrame:
    pattern_cols = [c for c in (pattern_cols or CANDIDATE_PATTERN_COLS) if c in feats.columns]
    if not pattern_cols:
        return pd.DataFrame({"direction": np.nan, "confidence": 0.0, "strength": 0.0,
                              "state": "NO_PATTERNS"}, index=feats.index)

    calibrations = {}
    for col in pattern_cols:
        calibrations[col] = causal_pattern_calibration(feats, label, col, refit_every=refit_every,
                                                         min_history=min_history)

    n = len(feats)
    weighted_dir_sum = np.zeros(n)
    weight_sum = np.zeros(n)
    any_active = np.zeros(n, dtype=bool)

    for col in pattern_cols:
        active = feats[col].fillna(0.0).to_numpy() > 0.5
        any_active |= active
        d = calibrations[col][f"{col}__empirical_direction"].to_numpy()
        c = calibrations[col][f"{col}__empirical_confidence"].to_numpy()
        w = np.where(active, c, 0.0)
        weighted_dir_sum += np.where(active, d * w, 0.0)
        weight_sum += w

    direction = np.divide(weighted_dir_sum, weight_sum, out=np.zeros(n), where=weight_sum > 0)
    direction = np.sign(direction)
    confidence = np.clip(weight_sum / max(len(pattern_cols), 1), 0.0, 1.0)
    confidence = np.where(any_active, confidence, 0.0)
    direction = np.where(any_active, direction, np.nan)

    state = np.where(~any_active, "NO_PATTERN_ACTIVE",
                      np.where(direction > 0, "BULLISH_PATTERN", np.where(direction < 0, "BEARISH_PATTERN", "NEUTRAL_PATTERN")))

    return pd.DataFrame({"direction": direction, "confidence": confidence,
                          "strength": confidence, "state": state}, index=feats.index)
