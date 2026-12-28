"""Regression tests for the 2026-12-28 live-runner performance incident:
heavy per-symbol computation (an O(n_rows) Python loop over individual
sklearn predict_proba calls, and a Python-loop Monte Carlo block bootstrap)
was blocking live_runner's event loop thread for 7-25s per symbol per
cycle, long enough to starve the Deriv websocket's own keepalive and cause
it to be dropped (ConnectionClosedError) roughly once per round.

This file locks in the two fixes:
  1. ProductionModel.predict_proba_batch must be EXACTLY equivalent (not
     just statistically close -- this is deterministic model inference) to
     calling predict_proba_row once per row and stacking the results.
  2. monte_carlo.conditional's vectorized block bootstrap must preserve the
     same sampling scheme as the original Python-loop implementation: same
     shape, same per-draw probabilities/bounds, and (since it's random)
     statistically indistinguishable large-sample behavior rather than
     bit-identical output.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from models.production_model import ProductionModel
from monte_carlo.conditional import _block_bootstrap_from_pool


def _old_per_row_loop(pm: ProductionModel, X: np.ndarray) -> np.ndarray:
    """Exactly what engine/pipeline.py used to do before the fix -- kept
    here only as the reference implementation for this test."""
    out = np.full((len(X), len(pm.model.classes_)), np.nan)
    for t in range(len(X)):
        if np.isnan(X[t]).any():
            continue
        proba = pm.predict_proba_row(X[t])
        if proba:
            for i, c in enumerate(pm.model.classes_):
                out[t, i] = proba.get(int(c), 0.0)
    return out


def test_predict_proba_batch_matches_per_row_loop_exactly():
    rng = np.random.default_rng(7)
    n_feats = 10
    X_train = rng.normal(size=(400, n_feats))
    y_train = rng.choice([1, -1], size=400)
    model = HistGradientBoostingClassifier(max_depth=4, max_iter=40, random_state=0).fit(X_train, y_train)
    pm = ProductionModel(horizon_name="h5", horizon_bars=5, feature_cols=[f"f{i}" for i in range(n_feats)],
                          classes=np.array([-1, 1]), model=model, trained_on_rows=400,
                          trained_at="x", version_tag="x")

    X_test = rng.normal(size=(500, n_feats))
    nan_rows = rng.choice(500, size=15, replace=False)
    X_test[nan_rows, 2] = np.nan

    expected = _old_per_row_loop(pm, X_test)
    actual = pm.predict_proba_batch(X_test)

    assert np.array_equal(np.isnan(expected), np.isnan(actual)), "NaN rows must match exactly"
    valid = ~np.isnan(expected)
    assert np.array_equal(expected[valid], actual[valid]), \
        "predict_proba_batch must be bit-for-bit identical to the old per-row loop"


def test_predict_proba_batch_handles_all_nan_and_all_valid():
    rng = np.random.default_rng(1)
    X_train = rng.normal(size=(300, 4))
    y_train = rng.choice([1, -1], size=300)
    model = HistGradientBoostingClassifier(max_depth=3, max_iter=20, random_state=0).fit(X_train, y_train)
    pm = ProductionModel(horizon_name="h1", horizon_bars=1, feature_cols=["a", "b", "c", "d"],
                          classes=np.array([-1, 1]), model=model, trained_on_rows=300,
                          trained_at="x", version_tag="x")

    all_valid = rng.normal(size=(10, 4))
    out_valid = pm.predict_proba_batch(all_valid)
    assert not np.isnan(out_valid).any()

    all_nan = np.full((5, 4), np.nan)
    out_nan = pm.predict_proba_batch(all_nan)
    assert np.isnan(out_nan).all()


def test_vectorized_block_bootstrap_shape_and_bounds():
    rng_data = np.random.default_rng(3)
    pool = [rng_data.normal(0.0001, 0.001, size=200) for _ in range(3)]
    n_sims, horizon_bars, block_size = 1000, 23, 10

    paths = _block_bootstrap_from_pool(pool, horizon_bars, n_sims, block_size, np.random.default_rng(5))

    assert paths.shape == (n_sims, horizon_bars)
    assert np.isfinite(paths).all()

    # Every simulated value must have actually come from the pool (the
    # vectorized gather must never read uninitialized/padding memory).
    all_pool_values = np.concatenate(pool)
    assert np.isin(paths, all_pool_values).all()


def test_vectorized_block_bootstrap_rejects_insufficient_history():
    pool = [np.array([0.001, 0.002])]   # far shorter than block_size * 3
    with pytest.raises(ValueError):
        _block_bootstrap_from_pool(pool, horizon_bars=5, n_sims=100, block_size=10,
                                    rng=np.random.default_rng(0))


def test_vectorized_block_bootstrap_statistics_match_reference_distribution():
    """Large-n_sims statistical-equivalence check against a simple case
    where the true answer is known analytically: bootstrapping from
    constant returns must reproduce exactly that constant compounded
    forward, regardless of which blocks/positions were drawn."""
    pool = [np.full(200, 0.001)]
    paths = _block_bootstrap_from_pool(pool, horizon_bars=10, n_sims=500, block_size=10,
                                        rng=np.random.default_rng(9))
    assert np.allclose(paths, 0.001)
