"""
ML Engine (spec sections 12-14): horizon-specific directional classifiers.

Per the spec: gradient boosting / logistic calibration / ensemble FIRST,
deep learning only if it beats simpler models out-of-sample (not attempted
yet -- there is no evidence simpler models work, so there is nothing for a
deep model to beat; building one now would be exactly the "toy
implementation chasing complexity" the spec's build philosophy forbids).

sklearn's HistGradientBoostingClassifier is used rather than
LightGBM/XGBoost (unavailable in this sandbox, would need installing) --
it is a legitimate, actively-maintained gradient boosting implementation
and is already this project's configured default (config.yaml:
model.algorithm). A logistic-regression baseline is trained alongside it,
per spec section 12's explicit mention of "logistic calibration," and
because a simple linear baseline is the right sanity check against a
nonlinear model quietly overfitting noise.

Every fit here must only ever see training rows handed to it by
backtest/purged_cv.py's purged splits -- this module performs NO splitting
of its own and trusts the caller for that, by design (one isolated place
responsible for purge/embargo logic, not duplicated per model).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

MODEL_VERSION = "ml_v1"


@dataclass
class FoldResult:
    fold_index: int
    n_train: int
    n_test: int
    y_true: np.ndarray
    proba_hgb: np.ndarray       # P(class) columns in `classes_` order, HistGradientBoosting
    proba_logreg: np.ndarray    # same, logistic regression baseline
    classes: np.ndarray
    feature_cols: list[str] = field(default_factory=list)


def fit_predict_fold(X_train: np.ndarray, y_train: np.ndarray,
                      X_test: np.ndarray, y_test: np.ndarray,
                      classes: np.ndarray, feature_cols: list[str],
                      fold_index: int, random_state: int = 0) -> FoldResult | None:
    """Trains both models on this fold's training rows ONLY, predicts on the
    held-out test rows. Rows with NaN features are dropped (warm-up rows) --
    never imputed with a value that could encode cross-row information."""
    train_valid = ~np.isnan(X_train).any(axis=1) & ~np.isnan(y_train)
    test_valid = ~np.isnan(X_test).any(axis=1) & ~np.isnan(y_test)
    X_train, y_train = X_train[train_valid], y_train[train_valid]
    X_test, y_test = X_test[test_valid], y_test[test_valid]

    if len(X_train) < 50 or len(X_test) == 0:
        return None
    if len(np.unique(y_train)) < 2:
        return None  # a single-class training fold can't produce a meaningful probability

    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    hgb = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05,
                                          random_state=random_state)
    hgb.fit(X_train, y_train)  # tree model: no need for scaling, kept unscaled for interpretability

    logreg = LogisticRegression(max_iter=1000, C=1.0)
    logreg.fit(X_train_s, y_train)

    def _align_proba(model, X):
        """Pads a model's predict_proba to the FULL class set (a training
        fold missing a class would otherwise silently misalign columns)."""
        raw = model.predict_proba(X)
        aligned = np.zeros((len(X), len(classes)))
        for i, c in enumerate(model.classes_):
            j = int(np.where(classes == c)[0][0])
            aligned[:, j] = raw[:, i]
        return aligned

    return FoldResult(
        fold_index=fold_index, n_train=len(X_train), n_test=len(X_test),
        y_true=y_test, proba_hgb=_align_proba(hgb, X_test),
        proba_logreg=_align_proba(logreg, X_test_s),
        classes=classes, feature_cols=feature_cols,
    )
