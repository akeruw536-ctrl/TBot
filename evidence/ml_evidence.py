"""Adapts the ML engine's (models/ml.py, models/production_model.py)
calibrated probabilities into the standardized evidence shape, so the ML
model is just one more evidence source to fuse/fusion.py's multi-evidence
combiner -- not a privileged special case."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ml_proba_to_evidence(p_up: pd.Series, p_down: pd.Series) -> pd.DataFrame:
    direction = np.sign(p_up.to_numpy() - p_down.to_numpy())
    confidence = np.abs(p_up.to_numpy() - p_down.to_numpy())
    state = np.where(direction > 0, "ML_BULLISH", np.where(direction < 0, "ML_BEARISH", "ML_NEUTRAL"))
    return pd.DataFrame({"direction": direction, "confidence": confidence,
                          "strength": confidence, "state": state}, index=p_up.index)
