"""Adapts the statistical analogue engine's (models/statistical.py) output
into the standardized evidence shape."""

from __future__ import annotations

import numpy as np
import pandas as pd


def analogue_to_evidence(analogue_mean_outcome: pd.Series, analogue_agreement: pd.Series,
                          analogue_count: pd.Series, min_count: int = 5) -> pd.DataFrame:
    has_analogue = (analogue_count.to_numpy() >= min_count) & analogue_mean_outcome.notna().to_numpy()
    direction = np.where(has_analogue, np.sign(analogue_mean_outcome.fillna(0.0).to_numpy()), np.nan)
    # agreement is in [0,1] centered at 0.5-for-coinflip; rescale to a 0..1 confidence.
    confidence = np.where(has_analogue, np.clip((analogue_agreement.fillna(0.5).to_numpy() - 0.5) * 2.0, 0, 1), 0.0)
    state = np.where(~has_analogue, "INSUFFICIENT_ANALOGUES",
                      np.where(direction > 0, "ANALOGUES_BULLISH",
                               np.where(direction < 0, "ANALOGUES_BEARISH", "ANALOGUES_NEUTRAL")))
    return pd.DataFrame({"direction": direction, "confidence": confidence,
                          "strength": confidence, "state": state}, index=analogue_mean_outcome.index)
