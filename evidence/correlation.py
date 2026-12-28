"""
Evidence Correlation Tracking (spec sections 6C, 11, 12): "several models
may be highly correlated" -- measured explicitly here rather than assumed,
and converted into per-source fusion weights so a redundant source doesn't
get counted as if it were independent confirmation.

CAUSALITY: correlation is computed over a TRAILING rolling window ending at
(and including) each row, never using data from after that row -- the same
discipline as every other historically-conditioned module in this project.
This is a real, if moderate, leak risk (a plain `.corr()` over the whole
history would leak), which is why it's implemented with an explicit
rolling window rather than a single global correlation matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def signed_score(evidence: pd.DataFrame) -> pd.Series:
    """direction * confidence -- a single signed number per row representing
    this evidence source's net lean, used as the series correlation is
    computed over."""
    return evidence["direction"].fillna(0.0) * evidence["confidence"].fillna(0.0)


def rolling_pairwise_correlation(signed_scores: dict[str, pd.Series], window: int = 500,
                                  min_periods: int = 100) -> dict[tuple, pd.Series]:
    """Returns {(name_a, name_b): rolling_corr_series} for every unordered
    pair, each causal (trailing window, no centering, no future data)."""
    names = list(signed_scores.keys())
    out = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out[(a, b)] = signed_scores[a].rolling(window, min_periods=min_periods).corr(signed_scores[b])
    return out


def independence_weights(signed_scores: dict[str, pd.Series], window: int = 500,
                          min_periods: int = 100) -> pd.DataFrame:
    """For each row and each evidence source, a weight in (0, 1] that is
    LOWER when that source is, on average, highly correlated with the
    OTHER sources right now -- weight = 1 / (1 + mean(|corr with others|)).
    An evidence source perfectly correlated with two others gets roughly a
    third of the fusion weight a genuinely independent source would, rather
    than being silently double/triple counted."""
    names = list(signed_scores.keys())
    pairwise = rolling_pairwise_correlation(signed_scores, window=window, min_periods=min_periods)

    weights = {}
    for name in names:
        others = [n for n in names if n != name]
        if not others:
            weights[name] = pd.Series(1.0, index=next(iter(signed_scores.values())).index)
            continue
        abs_corrs = []
        for other in others:
            key = (name, other) if (name, other) in pairwise else (other, name)
            abs_corrs.append(pairwise[key].abs())
        mean_abs_corr = pd.concat(abs_corrs, axis=1).mean(axis=1).fillna(0.0)
        weights[name] = 1.0 / (1.0 + mean_abs_corr)

    return pd.DataFrame(weights)
