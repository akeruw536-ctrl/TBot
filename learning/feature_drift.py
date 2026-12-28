"""
Feature Drift Monitoring (spec section 29) -- deliberately SEPARATE from
learning/online_learning.py's DriftMonitor, which only tracks rolling
trade-outcome accuracy (performance drift). This module asks a different
question entirely: has the DISTRIBUTION OF INPUTS changed, independent of
whether we can yet tell if that's hurting performance? A feature can drift
long before enough settled trades accumulate to show up as a performance
drop -- catching it here is strictly earlier warning, not a duplicate signal.

Three independent things are tracked, per spec section 29's explicit list,
and reported as separate fields (never collapsed into one "drift" bool):
  1. Population Stability Index (PSI) per feature -- the standard
     industry threshold bands (0.1 / 0.25) are used as-is, not reinvented.
  2. Kolmogorov-Smirnov two-sample test per feature -- catches distribution
     SHAPE changes that PSI's binned approach can miss.
  3. Missingness-rate change and regime-frequency change -- distinct
     failure modes (a sensor going dark, or a market regime becoming rarer)
     that a pure value-distribution test does not surface.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats


PSI_WARN_THRESHOLD = 0.1
PSI_ALERT_THRESHOLD = 0.25


@dataclass
class FeatureDriftResult:
    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    reference_missing_rate: float
    current_missing_rate: float
    missingness_delta: float
    psi_flag: str   # "stable" | "moderate_shift" | "significant_shift"
    ks_flag: str    # "stable" | "shifted"


@dataclass
class DriftReport:
    feature_results: list[FeatureDriftResult]
    regime_frequency_reference: dict
    regime_frequency_current: dict
    regime_frequency_max_abs_delta: float
    any_significant_feature_drift: bool
    drifted_features: list[str] = field(default_factory=list)


def _psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Standard PSI: bin edges from the REFERENCE distribution only (so
    this is a one-directional comparison, as PSI is meant to be -- 'has the
    current population moved away from what the model was trained on',
    not a symmetric distance)."""
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) < 20 or len(current) < 20:
        return float("nan")
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if len(edges) < 3:
        return 0.0   # reference has near-zero variance; nothing meaningful to compare
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_pct = np.clip(ref_counts / max(len(reference), 1), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(len(current), 1), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_feature_drift(reference_feats: pd.DataFrame, current_feats: pd.DataFrame,
                           regime_labels_reference: pd.Series | None = None,
                           regime_labels_current: pd.Series | None = None,
                           feature_cols: list[str] | None = None) -> DriftReport:
    feature_cols = feature_cols or [c for c in reference_feats.columns
                                     if reference_feats[c].dtype.kind in "fc" and c in current_feats.columns]
    results = []
    for col in feature_cols:
        ref_col = reference_feats[col].to_numpy(dtype=float)
        cur_col = current_feats[col].to_numpy(dtype=float)
        ref_missing = float(np.isnan(ref_col).mean()) if len(ref_col) else float("nan")
        cur_missing = float(np.isnan(cur_col).mean()) if len(cur_col) else float("nan")

        psi = _psi(ref_col, cur_col)
        ref_valid, cur_valid = ref_col[np.isfinite(ref_col)], cur_col[np.isfinite(cur_col)]
        if len(ref_valid) >= 20 and len(cur_valid) >= 20:
            ks_stat, ks_p = stats.ks_2samp(ref_valid, cur_valid)
        else:
            ks_stat, ks_p = float("nan"), float("nan")

        psi_flag = ("stable" if not np.isfinite(psi) or psi < PSI_WARN_THRESHOLD
                     else "moderate_shift" if psi < PSI_ALERT_THRESHOLD else "significant_shift")
        ks_flag = "stable" if not np.isfinite(ks_p) or ks_p > 0.01 else "shifted"

        results.append(FeatureDriftResult(
            feature=col, psi=psi, ks_statistic=float(ks_stat), ks_pvalue=float(ks_p),
            reference_missing_rate=ref_missing, current_missing_rate=cur_missing,
            missingness_delta=abs(cur_missing - ref_missing) if np.isfinite(ref_missing) and np.isfinite(cur_missing) else float("nan"),
            psi_flag=psi_flag, ks_flag=ks_flag,
        ))

    regime_ref_freq, regime_cur_freq, max_delta = {}, {}, 0.0
    if regime_labels_reference is not None and regime_labels_current is not None:
        regime_ref_freq = regime_labels_reference.value_counts(normalize=True).to_dict()
        regime_cur_freq = regime_labels_current.value_counts(normalize=True).to_dict()
        all_regimes = set(regime_ref_freq) | set(regime_cur_freq)
        max_delta = max((abs(regime_ref_freq.get(r, 0.0) - regime_cur_freq.get(r, 0.0)) for r in all_regimes), default=0.0)

    drifted = [r.feature for r in results if r.psi_flag == "significant_shift" or r.ks_flag == "shifted"]
    return DriftReport(
        feature_results=results, regime_frequency_reference=regime_ref_freq,
        regime_frequency_current=regime_cur_freq, regime_frequency_max_abs_delta=float(max_delta),
        any_significant_feature_drift=len(drifted) > 0, drifted_features=drifted,
    )
