"""
Probability Calibration (spec sections 7-8): "raw model score must NOT
automatically be treated as a calibrated probability."

HistGradientBoostingClassifier.predict_proba() output is a RAW SCORE -- a
tree ensemble's class-fraction estimate, which is well known to be
systematically overconfident at the extremes (pushed toward 0/1 more than
true frequencies warrant). This module fits an isotonic regression on top
of it, mapping raw score -> calibrated probability using held-out
(never-seen-by-the-raw-model) data, and keeps both numbers distinguishable
downstream:

    raw_score -> calibrated_probability -> uncertainty

CAUSALITY: the isotonic calibrator is fit ONCE on a held-out calibration
slice that the underlying classifier was NOT trained on (the standard
two-stage calibration split), and is then applied going forward to new
data -- it never adapts using future information relative to whatever it's
calibrating.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression


@dataclass
class CalibratedModel:
    raw_model: object               # the underlying classifier (predict_proba-capable)
    calibrator_up: IsotonicRegression
    calibrator_down: IsotonicRegression
    calibration_n: int

    def predict(self, X: np.ndarray) -> dict:
        """Returns {"p_up_raw", "p_down_raw", "p_up_calibrated", "p_down_calibrated"}
        for one row -- BOTH numbers are kept, specifically so a caller can
        verify calibration actually changed something rather than being a
        no-op wrapper."""
        proba = self.raw_model.predict_proba(X.reshape(1, -1))[0]
        classes = self.raw_model.classes_
        raw = {int(c): float(p) for c, p in zip(classes, proba)}
        p_up_raw = raw.get(1, 0.0)
        p_down_raw = raw.get(-1, 0.0)
        return {
            "p_up_raw": p_up_raw, "p_down_raw": p_down_raw,
            "p_up_calibrated": float(self.calibrator_up.predict([p_up_raw])[0]),
            "p_down_calibrated": float(self.calibrator_down.predict([p_down_raw])[0]),
        }


def fit_calibration(raw_model, X_calib: np.ndarray, y_calib: np.ndarray) -> CalibratedModel | None:
    """X_calib/y_calib: a slice the raw_model was NOT trained on (e.g. the
    tail of the training window held back specifically for this)."""
    valid = ~np.isnan(X_calib).any(axis=1) & ~np.isnan(y_calib)
    X_calib, y_calib = X_calib[valid], y_calib[valid]
    if len(X_calib) < 100:
        return None

    proba = raw_model.predict_proba(X_calib)
    classes = raw_model.classes_
    up_idx = int(np.where(classes == 1)[0][0]) if 1 in classes else None
    down_idx = int(np.where(classes == -1)[0][0]) if -1 in classes else None
    if up_idx is None or down_idx is None:
        return None

    cal_up = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    cal_up.fit(proba[:, up_idx], (y_calib == 1).astype(float))
    cal_down = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    cal_down.fit(proba[:, down_idx], (y_calib == -1).astype(float))

    return CalibratedModel(raw_model=raw_model, calibrator_up=cal_up, calibrator_down=cal_down,
                            calibration_n=len(X_calib))
