"""
Anomaly Detector (spec section 19): "the model must know when 'I don't
know.'" If the current feature state is outside the distribution the rest
of the engine has actually seen before, every downstream confidence number
is unreliable by construction -- no amount of fusion/calibration logic can
fix a model being asked to extrapolate into territory it has no history
for. This is deliberately the FIRST line of defense for the fail-safe
principle (section 48): a high anomaly score should force NO_TRADE
regardless of how confident everything else looks.

Same causal discipline as models/statistical.py: fit on an EXPANDING window
of only already-elapsed data, refit periodically, never let a row's own
anomaly score be influenced by anything after it. Uses a robust
Mahalanobis-type distance (via a shrinkage covariance estimate, which is
numerically stable even with highly correlated engineered features, unlike
a plain empirical covariance) rather than IsolationForest, specifically so
the score has a clear, explainable meaning: "how many typical standard
deviations away from the historical feature distribution is this state,"
not an opaque ensemble score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from scipy import stats as sp_stats

MODEL_ID = "anomaly_mahalanobis_v1"


def build_anomaly_scores(feats: pd.DataFrame, feature_cols: list[str] | None = None,
                          refit_every: int = 300, min_history: int = 500,
                          max_window: int = 5000) -> pd.DataFrame:
    """Returns anomaly_score (chi2 percentile, 0..1; higher = more unusual)
    and anomaly_distance (raw Mahalanobis distance) per row. NaN during
    warm-up (min_history not yet reached)."""
    if feature_cols is None:
        feature_cols = [c for c in feats.columns if feats[c].dtype.kind in "fc" and c != "epoch"]

    X_full = feats[feature_cols].to_numpy(dtype=float)
    n, p = X_full.shape
    scores = np.full(n, np.nan)
    distances = np.full(n, np.nan)

    model: LedoitWolf | None = None
    mean_: np.ndarray | None = None

    for t in range(min_history, n):
        if model is None or (t - min_history) % refit_every == 0:
            window_start = max(0, t - max_window)
            train = X_full[window_start:t]  # strictly PAST data, never includes row t
            valid = ~np.isnan(train).any(axis=1)
            train = train[valid]
            if len(train) < max(2 * p, 50):
                continue
            try:
                model = LedoitWolf().fit(train)
                mean_ = train.mean(axis=0)
            except Exception:  # noqa: BLE001 - degenerate covariance on tiny/collinear windows
                model = None
                continue

        row = X_full[t]
        if model is None or np.isnan(row).any():
            continue
        diff = row - mean_
        try:
            dist2 = float(diff @ model.precision_ @ diff.T)
        except Exception:  # noqa: BLE001
            continue
        distances[t] = np.sqrt(max(dist2, 0.0))
        # Under the fitted Gaussian approximation, dist2 ~ chi2(p) -- convert
        # to a percentile so "anomaly_score" has a stable, comparable 0..1
        # meaning across different feature-set sizes.
        scores[t] = float(sp_stats.chi2.cdf(dist2, df=p))

    out = pd.DataFrame({"anomaly_score": scores, "anomaly_distance": distances}, index=feats.index)
    out["model_id"] = MODEL_ID
    return out
