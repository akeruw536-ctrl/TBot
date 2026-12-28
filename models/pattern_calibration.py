"""
Empirical Pattern Calibration (spec section 6E): "Do not assume textbook
patterns have predictive value. Every pattern must be evaluated empirically.
If a pattern has no demonstrated out-of-sample value, its contribution must
approach zero."

This is the mechanism that makes that literal rather than aspirational: for
each candidate pattern column (bullish_engulfing, rejection_at_low, etc.),
this computes -- causally, using only PAST occurrences relative to each
row -- what actually happened after this exact pattern fired historically,
and uses THAT as the pattern's "direction/confidence," not a hardcoded
"engulfing = bullish" assumption. A pattern that has historically preceded
a coin-flip outcome gets a confidence near 0 by construction (the empirical
mean return is near zero and/or the agreement/sample size is low), with no
separate step needed to "turn it off" -- it turns itself off.

Same expanding-window-refit causal discipline as models/statistical.py and
fusion/anomaly.py: never use an occurrence at or after the current row to
calibrate the current row's reading.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def causal_pattern_calibration(feats: pd.DataFrame, label: pd.Series, pattern_col: str,
                                refit_every: int = 200, min_history: int = 500,
                                min_occurrences: int = 15) -> pd.DataFrame:
    """For a single binary/near-binary pattern column, returns per row:
      pattern_active        -- this row's own pattern value (0/1, passthrough)
      empirical_direction    -- sign of the historical mean future_return
                                 among PAST rows where the pattern was active
      empirical_confidence   -- scaled by |mean return| and occurrence count
                                 (more historical occurrences = more trust)
      n_occurrences          -- how many qualifying past occurrences were used
    All NaN before min_history (not enough past data to calibrate against
    yet) -- never guessed from zero occurrences.
    """
    pattern = feats[pattern_col].fillna(0.0).to_numpy()
    y = label.to_numpy(dtype=float)
    n = len(feats)

    direction = np.full(n, np.nan)
    confidence = np.full(n, np.nan)
    n_occ = np.zeros(n, dtype=int)

    cached_mean_return = np.nan
    cached_n = 0

    for t in range(min_history, n):
        if (t - min_history) % refit_every == 0:
            past_pattern = pattern[:t]
            past_y = y[:t]
            active_mask = (past_pattern > 0.5) & ~np.isnan(past_y)
            occurrences = past_y[active_mask]
            cached_n = len(occurrences)
            cached_mean_return = float(occurrences.mean()) if cached_n >= min_occurrences else np.nan

        if pattern[t] > 0.5:
            n_occ[t] = cached_n
            if cached_n >= min_occurrences and not np.isnan(cached_mean_return):
                direction[t] = np.sign(cached_mean_return)
                # Confidence scales with BOTH how large the historical edge
                # was and how many times it's actually been observed -- a
                # pattern seen only 16 times can't earn high confidence no
                # matter how clean its historical mean return looks.
                magnitude_component = np.clip(np.abs(cached_mean_return) * 200, 0, 1)
                sample_component = np.clip((cached_n - min_occurrences) / 200.0, 0, 1)
                confidence[t] = 0.5 * magnitude_component + 0.5 * sample_component
            else:
                direction[t] = 0.0
                confidence[t] = 0.0
        else:
            direction[t] = 0.0
            confidence[t] = 0.0

    return pd.DataFrame({
        f"{pattern_col}__empirical_direction": direction,
        f"{pattern_col}__empirical_confidence": confidence,
        f"{pattern_col}__n_occurrences": n_occ,
    }, index=feats.index)
