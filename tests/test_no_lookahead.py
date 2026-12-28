"""
Look-ahead leakage regression test (spec section 54: "Include backtesting
tests designed specifically to detect look-ahead leakage").

Method: compute the full feature set on a candle series truncated to the
first N bars, then again on the full series, and assert that every feature
value at bar N-1 is IDENTICAL between the two runs. If any feature at a
given bar changes depending on what data comes AFTER it, that feature is
using future information -- full stop. This tests the actual pipeline code,
not a hand-picked example, so it catches leakage anywhere in structure,
trend, momentum, volatility, or pattern features, including in future edits.

Run with: python -m pytest tests/test_no_lookahead.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.historical import simulate_ticks, build_candles
from features.technical import build_all_features
from features.multi_timeframe import build_multi_timeframe_features
from regime.classifier import classify_regime
from models.targets import build_labels
from models.statistical import build_statistical_pattern_features
from fusion.anomaly import build_anomaly_scores
from models.pattern_calibration import causal_pattern_calibration


def _candles(symbol="R_10", n_ticks=40000, timeframe="1m"):
    ticks = simulate_ticks(symbol, n_ticks, seed=7)
    return build_candles(ticks, timeframe)


@pytest.mark.parametrize("cut_fraction", [0.5, 0.7, 0.9])
def test_single_timeframe_features_no_lookahead(cut_fraction):
    candles = _candles()
    cut = int(len(candles) * cut_fraction)
    assert cut > 300, "test needs enough history to clear warm-up windows"

    full_feats = build_all_features(candles)
    truncated_feats = build_all_features(candles.iloc[:cut].reset_index(drop=True))

    # Compare every row that exists in BOTH outputs (0..cut-1). Any feature
    # that used future data would differ here once more history was appended
    # after it in the full run.
    common_cols = [c for c in full_feats.columns if c in truncated_feats.columns]
    a = full_feats.iloc[:cut][common_cols].reset_index(drop=True)
    b = truncated_feats[common_cols].reset_index(drop=True)

    mismatches = []
    for col in common_cols:
        # Compare with NaN-aware equality; small float noise tolerance.
        same = np.isclose(a[col], b[col], equal_nan=True, rtol=1e-9, atol=1e-12)
        if not same.all():
            bad_rows = np.where(~same)[0]
            mismatches.append((col, len(bad_rows), bad_rows[:3].tolist()))

    assert not mismatches, (
        f"Look-ahead leakage detected in {len(mismatches)} feature column(s) "
        f"at cut_fraction={cut_fraction}: {mismatches[:10]}"
    )


def test_multi_timeframe_merge_no_lookahead():
    """Same test, but through the multi-timeframe merge path -- this is the
    one most likely to leak if merge_asof direction or the candle epoch
    convention (open-time vs close-time labeling) is ever changed carelessly."""
    ticks = simulate_ticks("R_10", 400000, seed=7)
    candles_by_tf = {tf: build_candles(ticks, tf) for tf in ("1m", "5m", "15m")}

    cut_1m = int(len(candles_by_tf["1m"]) * 0.7)
    cut_epoch = candles_by_tf["1m"].iloc[cut_1m - 1]["epoch"]

    truncated_by_tf = {
        tf: df[df["epoch"] <= cut_epoch].reset_index(drop=True)
        for tf, df in candles_by_tf.items()
    }

    full_merged = build_multi_timeframe_features(candles_by_tf, base_timeframe="1m")
    truncated_merged = build_multi_timeframe_features(truncated_by_tf, base_timeframe="1m")

    full_slice = full_merged[full_merged["epoch"] <= cut_epoch].reset_index(drop=True)
    trunc_slice = truncated_merged.reset_index(drop=True)

    assert len(full_slice) == len(trunc_slice), (
        f"row count mismatch: {len(full_slice)} vs {len(trunc_slice)} -- "
        f"merge_asof boundary behavior may differ between the two runs"
    )

    common_cols = [c for c in full_slice.columns if c in trunc_slice.columns]
    mismatches = []
    for col in common_cols:
        same = np.isclose(full_slice[col], trunc_slice[col], equal_nan=True, rtol=1e-9, atol=1e-12)
        if not same.all():
            mismatches.append((col, int((~same).sum())))

    assert not mismatches, f"Look-ahead leakage in multi-timeframe merge: {mismatches[:10]}"


@pytest.mark.parametrize("cut_fraction", [0.5, 0.8])
def test_regime_classifier_no_lookahead(cut_fraction):
    """The regime classifier recombines already-causal features via ffill/
    rolling/softmax -- none of which should be able to introduce leakage,
    but this is exactly the kind of downstream-of-features code that's easy
    to get subtly wrong later, so it gets the same mechanical check."""
    candles = _candles(n_ticks=300000)
    feats = build_all_features(candles)
    cut = int(len(feats) * cut_fraction)
    assert cut > 300

    full_regimes = classify_regime(feats)
    truncated_regimes = classify_regime(feats.iloc[:cut].reset_index(drop=True))

    common_cols = [c for c in full_regimes.columns
                   if c in truncated_regimes.columns and c not in ("regime_label", "model_id")]
    a = full_regimes.iloc[:cut][common_cols].reset_index(drop=True)
    b = truncated_regimes[common_cols].reset_index(drop=True)

    mismatches = []
    for col in common_cols:
        same = np.isclose(a[col], b[col], equal_nan=True, rtol=1e-9, atol=1e-12)
        if not same.all():
            mismatches.append((col, int((~same).sum())))
    assert not mismatches, f"Look-ahead leakage in regime classifier: {mismatches}"

    label_mismatches = (full_regimes.iloc[:cut]["regime_label"].reset_index(drop=True)
                         != truncated_regimes["regime_label"].reset_index(drop=True)).sum()
    assert label_mismatches == 0, f"{label_mismatches} regime_label rows changed when future data was added"


def test_statistical_pattern_engine_no_lookahead():
    """The analogue-matching engine refits an expanding-window k-NN index
    periodically and purges any candidate whose label window could overlap
    the query row. This is the most leak-prone module written so far
    (k-NN search is exactly the kind of code where it's easy to
    accidentally let the index see the row being queried, or a row whose
    label overlaps it) -- same truncation check as everywhere else: feeding
    the model extra FUTURE rows must never change an earlier row's output."""
    candles = _candles(n_ticks=300000)
    feats = build_all_features(candles)
    horizon_bars = 5
    labels = build_labels(candles, {"h5": horizon_bars})
    feature_cols = [c for c in feats.columns if feats[c].dtype.kind in "fc" and c != "epoch"][:10]

    cut = 2000
    full = build_statistical_pattern_features(feats, labels, "future_return_h5", horizon_bars,
                                               feature_cols=feature_cols, k=10, refit_every=300,
                                               min_history=600)
    truncated = build_statistical_pattern_features(
        feats.iloc[:cut].reset_index(drop=True), labels.iloc[:cut].reset_index(drop=True),
        "future_return_h5", horizon_bars, feature_cols=feature_cols, k=10, refit_every=300,
        min_history=600,
    )

    a = full.iloc[:cut]["analogue_mean_outcome"].reset_index(drop=True)
    b = truncated["analogue_mean_outcome"].reset_index(drop=True)
    mismatches = (~np.isclose(a, b, equal_nan=True, rtol=1e-9, atol=1e-12)).sum()
    assert mismatches == 0, (
        f"{mismatches} rows' analogue_mean_outcome changed when future rows were appended "
        f"-- the k-NN index or purge boundary is leaking future information"
    )


def test_anomaly_detector_no_lookahead():
    """Same expanding-window refit pattern as the statistical pattern
    engine, same risk profile -- verified the same way."""
    candles = _candles(n_ticks=150000)
    feats = build_all_features(candles)
    feature_cols = [c for c in feats.columns if feats[c].dtype.kind in "fc" and c != "epoch"][:20]

    cut = 1500
    full = build_anomaly_scores(feats, feature_cols=feature_cols, min_history=600, refit_every=300)
    truncated = build_anomaly_scores(feats.iloc[:cut].reset_index(drop=True), feature_cols=feature_cols,
                                      min_history=600, refit_every=300)

    a = full.iloc[:cut]["anomaly_score"].reset_index(drop=True)
    b = truncated["anomaly_score"].reset_index(drop=True)
    mismatches = (~np.isclose(a, b, equal_nan=True, rtol=1e-9, atol=1e-12)).sum()
    assert mismatches == 0, f"{mismatches} rows' anomaly_score changed when future rows were appended"


def test_pattern_calibration_no_lookahead():
    """models/pattern_calibration.py (evidence/price_action_evidence.py's
    foundation) uses the same expanding-window-refit pattern as
    models/statistical.py -- same risk, same check."""
    candles = _candles(n_ticks=150000)
    feats = build_all_features(candles)
    labels = build_labels(candles, {"h5": 5})

    cut = 1500
    full = causal_pattern_calibration(feats, labels["future_return_h5"], "bullish_engulfing",
                                       refit_every=200, min_history=600)
    truncated = causal_pattern_calibration(feats.iloc[:cut].reset_index(drop=True),
                                            labels["future_return_h5"].iloc[:cut].reset_index(drop=True),
                                            "bullish_engulfing", refit_every=200, min_history=600)

    a = full.iloc[:cut]["bullish_engulfing__empirical_direction"].reset_index(drop=True)
    b = truncated["bullish_engulfing__empirical_direction"].reset_index(drop=True)
    mismatches = (~np.isclose(a, b, equal_nan=True, rtol=1e-9, atol=1e-12)).sum()
    assert mismatches == 0, f"{mismatches} rows' empirical pattern direction changed when future rows were appended"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
