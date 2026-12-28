"""
Live Model Calibration Tracking (spec section 33): "a model saying 0.80
should empirically be right about 80% of the time" -- checked continuously
against LIVE settled outcomes, not just once at walk-forward validation
time. Reuses backtest/metrics.py's reliability_table/brier_score functions
(the same math, same meaning) so a live calibration report is directly
comparable to the validation-time report it's meant to be checked against.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backtest.metrics import brier_score_multiclass, reliability_table


@dataclass
class CalibrationTracker:
    classes: list
    _y_true: list = field(default_factory=list)
    _proba: list = field(default_factory=list)

    def record(self, true_class, proba_vector: dict) -> None:
        self._y_true.append(true_class)
        self._proba.append([proba_vector.get(c, 0.0) for c in self.classes])

    def report(self, positive_class=1, n_bins: int = 10) -> dict:
        if len(self._y_true) < 20:
            return {"n": len(self._y_true), "note": "Fewer than 20 settled outcomes -- too early to assess calibration."}
        y_true = np.array(self._y_true)
        proba = np.array(self._proba)
        classes = np.array(self.classes)
        return {
            "n": len(y_true),
            "brier_score": brier_score_multiclass(y_true, proba, classes),
            "reliability": reliability_table(y_true, proba[:, int(np.where(classes == positive_class)[0][0])],
                                              positive_class, n_bins=n_bins),
        }
