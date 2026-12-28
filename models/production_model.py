"""
Production model training: fits ONE final model per horizon on a fixed
training window, for use at live/paper inference time.

This is deliberately separate from backtest/walkforward.py, which exists
ONLY to honestly measure out-of-sample performance via many small purged
folds -- those per-fold models are never meant to be deployed. This module
produces the single model object that a runner actually calls
.predict_proba() on for new bars, and is what gets versioned via
data/storage.py's model_versions table (spec section 39: "never silently
replace a production model").

CAUSALITY RULE FOR CALLERS: this must be fit ONLY on data strictly before
the point a paper/demo/live run begins treating bars as "new." Fitting it on
the same data later used to simulate trading would make every simulated
trade retroactively use a model that had already seen its own future --
app/backtest_runner.py enforces this via a hard train/live split index.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

MODEL_FAMILY = "production_direction_hgb"


@dataclass
class ProductionModel:
    horizon_name: str
    horizon_bars: int
    feature_cols: list[str]
    classes: np.ndarray
    model: HistGradientBoostingClassifier
    trained_on_rows: int
    trained_at: str
    version_tag: str

    def predict_proba_row(self, feature_row: np.ndarray) -> dict:
        """feature_row: 1D array matching self.feature_cols order. Returns
        {class_value: probability}; NaN features -> None (caller must treat
        as NO_TRADE -- a model should never guess from an incomplete
        feature vector)."""
        if np.isnan(feature_row).any():
            return None
        proba = self.model.predict_proba(feature_row.reshape(1, -1))[0]
        return {int(c): float(p) for c, p in zip(self.model.classes_, proba)}

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        """X: (n_rows, n_features) matching self.feature_cols order. Returns
        an (n_rows, n_classes) array in self.model.classes_ order, with a
        row of NaN wherever that row had any NaN feature -- numerically
        IDENTICAL to calling predict_proba_row on each row individually and
        stacking the results (verified against it directly before this was
        shipped), just computed in one call to the underlying sklearn model
        instead of one call per row.

        This exists because engine/pipeline.py used to call
        predict_proba_row in a `for t in range(len(merged_feats))` Python
        loop -- with ROLLING_WINDOW_BARS=4000, that's ~4000 individual
        sklearn predict_proba calls per symbol per cycle, each paying
        sklearn's per-call input-validation/dispatch overhead, which was a
        large share of the ~20s/symbol/cycle pipeline cost that led to the
        live_runner event-loop-starvation incident of 2026-12-28.
        HistGradientBoostingClassifier.predict_proba is already vectorized
        over rows -- calling it once on the whole batch does the same
        arithmetic in one dispatch instead of n_rows of them."""
        n_rows = X.shape[0]
        n_classes = len(self.model.classes_)
        out = np.full((n_rows, n_classes), np.nan)
        valid_mask = ~np.isnan(X).any(axis=1)
        if valid_mask.any():
            out[valid_mask] = self.model.predict_proba(X[valid_mask])
        return out


def train_production_model(X: np.ndarray, y: np.ndarray, feature_cols: list[str],
                            horizon_name: str, horizon_bars: int,
                            random_state: int = 0) -> ProductionModel | None:
    valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    X, y = X[valid], y[valid]
    if len(X) < 200 or len(np.unique(y)) < 2:
        return None

    model = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05,
                                            random_state=random_state)
    model.fit(X, y)
    trained_at = datetime.now(timezone.utc).isoformat()
    version_tag = f"{MODEL_FAMILY}_{horizon_name}_{trained_at.replace(':', '').replace('-', '')}"

    return ProductionModel(
        horizon_name=horizon_name, horizon_bars=horizon_bars, feature_cols=feature_cols,
        classes=np.array(sorted(np.unique(y))), model=model, trained_on_rows=len(X),
        trained_at=trained_at, version_tag=version_tag,
    )


def save_model(pm: ProductionModel, path: str) -> None:
    joblib.dump(pm, path)


def load_model(path: str) -> ProductionModel:
    return joblib.load(path)
