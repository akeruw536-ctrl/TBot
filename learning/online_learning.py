"""
Online Learning + Drift Detection + Model Versioning (spec sections 38-39).

Explicit spec requirement: "rolling windows, not instant rewrite after one
loss." DriftMonitor below accumulates settled-trade outcomes and only ever
flags drift (or recommends retraining) once a MINIMUM WINDOW of outcomes has
accumulated -- there is no code path that reacts to a single trade, won or
lost. A retrain recommendation is a recommendation, never an automatic
model swap: RetrainScheduler.should_retrain() returns a bool for a human or
an outer orchestrator to act on, and actually producing a new production
model always goes through models/production_model.py's explicit versioning
(a new version_tag, never an in-place overwrite) -- "never silently replace
a production model."
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class DriftReport:
    n_observations: int
    rolling_accuracy: float
    baseline_accuracy: float
    drift_detected: bool
    z_score: float
    reason: str


class DriftMonitor:
    """Tracks (predicted_direction_correct: bool) for the most recent
    `window_size` SETTLED trades (never unsettled/pending ones), and compares
    the rolling accuracy against the baseline accuracy measured at
    walk-forward validation time via a two-proportion z-test -- a principled
    "has performance degraded beyond what sampling noise alone would
    produce" check, not an arbitrary threshold."""

    def __init__(self, baseline_accuracy: float, window_size: int = 200, min_observations: int = 50,
                 z_threshold: float = 2.0):
        self.baseline_accuracy = baseline_accuracy
        self.window_size = window_size
        self.min_observations = min_observations
        self.z_threshold = z_threshold
        self._outcomes: deque = deque(maxlen=window_size)

    def record_outcome(self, correct: bool) -> None:
        self._outcomes.append(bool(correct))

    def check(self) -> DriftReport:
        n = len(self._outcomes)
        if n < self.min_observations:
            return DriftReport(n, float("nan"), self.baseline_accuracy, False,
                                float("nan"), f"Only {n}/{self.min_observations} observations -- too few to judge drift.")

        rolling_acc = float(np.mean(self._outcomes))
        p0 = self.baseline_accuracy
        se = np.sqrt(p0 * (1 - p0) / n) if 0 < p0 < 1 else float("nan")
        z = (rolling_acc - p0) / se if se and se > 0 else 0.0

        drifted = z <= -self.z_threshold  # only care about degradation, not improvement
        reason = (f"Rolling accuracy {rolling_acc:.3f} over {n} trades vs. baseline {p0:.3f} "
                  f"(z={z:.2f}, threshold={-self.z_threshold}).")
        return DriftReport(n, rolling_acc, p0, drifted, float(z), reason)


class RetrainScheduler:
    """Combines drift detection with a minimum time/volume-based cadence --
    retraining ONLY because of a single bad rolling window, with no minimum
    elapsed trade count, risks chasing noise rather than genuine regime
    change."""

    def __init__(self, drift_monitor: DriftMonitor, min_trades_between_retrains: int = 100):
        self.drift_monitor = drift_monitor
        self.min_trades_between_retrains = min_trades_between_retrains
        self.trades_since_last_retrain = 0

    def record_outcome(self, correct: bool) -> None:
        self.drift_monitor.record_outcome(correct)
        self.trades_since_last_retrain += 1

    def should_retrain(self) -> tuple[bool, str]:
        if self.trades_since_last_retrain < self.min_trades_between_retrains:
            return False, (f"Only {self.trades_since_last_retrain}/{self.min_trades_between_retrains} "
                            f"trades since last retrain.")
        report = self.drift_monitor.check()
        if report.drift_detected:
            return True, f"Drift detected: {report.reason}"
        return False, f"No drift detected: {report.reason}"

    def mark_retrained(self) -> None:
        self.trades_since_last_retrain = 0
