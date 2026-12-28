"""
Honest evaluation metrics for walk-forward results (spec sections 32-34, 50,
52): accuracy alone is not enough to know whether a model found anything
real, because a model can win on accuracy purely by predicting the majority
class, or look great on a badly-chosen metric while being poorly calibrated.
Every function here is a pure function of (y_true, predicted_probabilities)
-- no model fitting happens here, so nothing in this file can itself leak.
"""

from __future__ import annotations

import numpy as np


def majority_class_baseline_accuracy(y_train: np.ndarray, y_test: np.ndarray) -> float:
    """What accuracy you'd get on the test fold by always predicting the
    TRAINING set's majority class -- the single most important baseline,
    since a model must beat this to be doing anything at all."""
    if len(y_train) == 0 or len(y_test) == 0:
        return float("nan")
    values, counts = np.unique(y_train, return_counts=True)
    majority = values[np.argmax(counts)]
    return float((y_test == majority).mean())


def accuracy_from_proba(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    pred = classes[np.argmax(proba, axis=1)]
    return float((pred == y_true).mean())


def brier_score_multiclass(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    """Multi-class Brier score: mean squared distance between the predicted
    probability vector and the one-hot true label. Lower is better; 0 is
    perfect, and a model that is no better than chance on k balanced classes
    scores close to 2*(k-1)/k. Used (not plain accuracy) as the primary
    "is this model calibrated, not just lucky on argmax" check."""
    one_hot = np.zeros_like(proba)
    for i, c in enumerate(classes):
        one_hot[:, i] = (y_true == c).astype(float)
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def reliability_table(y_true: np.ndarray, proba_positive: np.ndarray, positive_class,
                       n_bins: int = 10) -> list[dict]:
    """Bins predictions by predicted probability of `positive_class` and
    reports the ACTUAL empirical frequency in each bin -- a well-calibrated
    model's predicted-vs-actual should track the diagonal. This is the
    literal operationalization of spec section 33: 'a model saying 0.80
    should empirically be right about 80% of the time.'"""
    y_binary = (y_true == positive_class).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(proba_positive, bins) - 1, 0, n_bins - 1)
    table = []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        table.append({
            "bin_range": (round(float(bins[b]), 2), round(float(bins[b + 1]), 2)),
            "n": int(mask.sum()),
            "mean_predicted": round(float(proba_positive[mask].mean()), 4),
            "empirical_frequency": round(float(y_binary[mask].mean()), 4),
        })
    return table
