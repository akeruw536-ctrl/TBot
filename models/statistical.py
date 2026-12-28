"""
Statistical Pattern Engine (spec section 11): "find historically similar
market states and look at what actually happened after them" -- implemented
as a causal, expanding-window k-nearest-neighbors search over the feature
space, NOT a single global fit.

CAUSALITY DESIGN: a naive implementation would fit one k-NN index on the
whole dataset and query every row against it -- but that lets row t's
analogue search see rows from AFTER t, which is look-ahead by definition
(the whole point is "what happened to similar states IN THE PAST"). Instead
this refits the index periodically on an EXPANDING window of only
already-elapsed data (refit_every bars), and additionally excludes any
candidate analogue whose own label window could overlap the query row
(the same purge logic as backtest/purged_cv.py, applied here too since this
module's output doubles as a feature for later rows).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

MODEL_ID = "statistical_analogue_v1"


def build_statistical_pattern_features(feats: pd.DataFrame, labels: pd.DataFrame,
                                        label_col: str, horizon_bars: int,
                                        feature_cols: list[str] | None = None,
                                        k: int = 20, refit_every: int = 200,
                                        min_history: int = 500) -> pd.DataFrame:
    """Returns one row per input row with:
      analogue_mean_outcome   -- mean of label_col over the k nearest PAST
                                  analogues (NaN until min_history is reached)
      analogue_agreement      -- fraction of those k analogues that agree on
                                  direction (sign of label_col), i.e. how
                                  consistent the historical outcome was
      analogue_count          -- how many valid (non-purged) analogues were
                                  actually available (< k during warm-up)
    """
    if feature_cols is None:
        feature_cols = [c for c in feats.columns
                         if feats[c].dtype.kind in "fc" and c not in ("epoch",)]

    X_full = feats[feature_cols].to_numpy(dtype=float)
    y_full = labels[label_col].to_numpy(dtype=float)
    n = len(feats)

    mean_outcome = np.full(n, np.nan)
    agreement = np.full(n, np.nan)
    count = np.zeros(n, dtype=int)

    scaler: RobustScaler | None = None
    index: NearestNeighbors | None = None
    index_valid_upto = 0  # exclusive: rows [0, index_valid_upto) are in the fitted index

    for t in range(min_history, n):
        # Refit periodically on an EXPANDING window of data strictly before
        # the purge boundary for row t -- never including t or anything
        # whose label window could overlap t.
        purge_boundary = max(t - horizon_bars, 0)
        if index is None or (t - min_history) % refit_every == 0:
            if purge_boundary < 2 * k:
                continue
            train_slice = X_full[:purge_boundary]
            valid_rows = ~np.isnan(train_slice).any(axis=1) & ~np.isnan(y_full[:purge_boundary])
            train_slice = train_slice[valid_rows]
            train_labels_idx = np.where(valid_rows)[0]
            if len(train_slice) < k:
                continue
            scaler = RobustScaler().fit(train_slice)
            index = NearestNeighbors(n_neighbors=min(k, len(train_slice)), algorithm="auto")
            index.fit(scaler.transform(train_slice))
            index_valid_upto = purge_boundary
            index_train_labels_idx = train_labels_idx

        query_row = X_full[t]
        if np.isnan(query_row).any() or index is None:
            continue

        dist, neighbor_pos = index.kneighbors(scaler.transform(query_row.reshape(1, -1)),
                                               return_distance=True)
        neighbor_orig_idx = index_train_labels_idx[neighbor_pos[0]]
        neighbor_labels = y_full[neighbor_orig_idx]
        valid_labels = neighbor_labels[~np.isnan(neighbor_labels)]
        if len(valid_labels) == 0:
            continue

        mean_outcome[t] = valid_labels.mean()
        same_sign = np.sign(valid_labels) == np.sign(mean_outcome[t])
        agreement[t] = same_sign.mean()
        count[t] = len(valid_labels)

    out = pd.DataFrame({
        "analogue_mean_outcome": mean_outcome,
        "analogue_agreement": agreement,
        "analogue_count": count,
    }, index=feats.index)
    out["model_id"] = MODEL_ID
    return out
