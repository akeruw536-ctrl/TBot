"""Structure Evidence Engine (spec section 6A). Reads features/structure.py's
already-causal swing/BOS/CHoCH/breakout columns and produces a standardized
direction/confidence/strength/state reading -- it introduces no new
temporal logic of its own, only recombination of existing per-row values."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe(feats: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    return feats[col].fillna(default) if col in feats.columns else pd.Series(default, index=feats.index)


def compute_structure_evidence(feats: pd.DataFrame) -> pd.DataFrame:
    structure_state = _safe(feats, "structure_state")
    bos_up = _safe(feats, "break_of_structure_up")
    bos_down = _safe(feats, "break_of_structure_down")
    choch_up = _safe(feats, "change_of_character_up")
    choch_down = _safe(feats, "change_of_character_down")
    breakout_up = _safe(feats, "breakout_up")
    breakout_down = _safe(feats, "breakout_down")
    breakout_fail_up = _safe(feats, "breakout_failure_up")
    breakout_fail_down = _safe(feats, "breakout_failure_down")
    retest_up = _safe(feats, "retest_up")
    retest_down = _safe(feats, "retest_down")

    direction = np.sign(structure_state.to_numpy())
    # A CHoCH against the prevailing structure state is the market TELLING
    # you the read is stale -- flip toward the change, don't ignore it.
    direction = np.where(choch_up > 0, 1.0, np.where(choch_down > 0, -1.0, direction))

    base_strength = np.abs(structure_state.to_numpy())
    confirming_bos = np.where(direction > 0, bos_up, np.where(direction < 0, bos_down, 0.0))
    confirming_breakout = np.where(direction > 0, breakout_up, np.where(direction < 0, breakout_down, 0.0))
    confirming_retest = np.where(direction > 0, retest_up, np.where(direction < 0, retest_down, 0.0))
    opposing_failure = np.where(direction > 0, breakout_fail_down.to_numpy(), breakout_fail_up.to_numpy())
    opposing_failure = np.where(direction < 0, breakout_fail_up.to_numpy(),
                                 np.where(direction > 0, breakout_fail_down.to_numpy(), 0.0))

    confidence = np.clip(
        0.4 * base_strength + 0.25 * confirming_bos + 0.2 * confirming_breakout
        + 0.15 * confirming_retest - 0.3 * opposing_failure, 0.0, 1.0,
    )
    strength = np.clip(base_strength + 0.3 * confirming_breakout, 0.0, 1.0)

    state = np.where(direction > 0, "UPTREND_STRUCTURE",
                      np.where(direction < 0, "DOWNTREND_STRUCTURE", "MIXED_STRUCTURE"))

    return pd.DataFrame({"direction": direction, "confidence": confidence,
                          "strength": strength, "state": state}, index=feats.index)
