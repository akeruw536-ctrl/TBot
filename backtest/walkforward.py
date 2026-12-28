"""
Walk-forward validation orchestrator (spec section 34-35): ties together
features, labels, purged CV splitting, model fitting, and honest metric
reporting into one reusable report-per-horizon pipeline.

This is the module that actually answers the project's central question --
not "can a model be fit" (trivial) but "does it generalize out-of-sample,
and is it calibrated" (the only thing that matters). Per spec section 52,
nothing here is allowed to report a fabricated or cherry-picked number: every
fold's test predictions are genuinely out-of-sample relative to that fold's
training set, and ALL folds' results are aggregated and reported, not just
the best one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtest.metrics import (accuracy_from_proba, brier_score_multiclass,
                               majority_class_baseline_accuracy, reliability_table)
from backtest.purged_cv import purged_walk_forward_splits
from models.ml import fit_predict_fold


@dataclass
class WalkForwardReport:
    horizon_name: str
    horizon_bars: int
    n_folds_run: int
    n_folds_skipped: int
    classes: list
    hgb_accuracy: float
    logreg_accuracy: float
    baseline_accuracy: float
    hgb_brier: float
    logreg_brier: float
    baseline_brier: float
    hgb_reliability: list = field(default_factory=list)
    n_test_rows_total: int = 0
    note: str = ""
    # Raw out-of-sample arrays, kept for threshold/decision-level analysis
    # (backtest/decision_backtest.py) without re-running the whole walk-forward.
    y_true: np.ndarray = field(default_factory=lambda: np.array([]))
    proba_hgb: np.ndarray = field(default_factory=lambda: np.array([]))


def _uniform_baseline_proba(y_test: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Chance-level probability vector (1/n_classes each) -- the reference
    point for 'this model knows literally nothing.'"""
    return np.full((len(y_test), len(classes)), 1.0 / len(classes))


def run_walk_forward(feats: pd.DataFrame, labels: pd.DataFrame, horizon_name: str,
                      horizon_bars: int, feature_cols: list[str], direction_col: str,
                      n_splits: int = 6, embargo_bars: int | None = None,
                      min_train_size: int = 500) -> WalkForwardReport:
    X_full = feats[feature_cols].to_numpy(dtype=float)
    y_full = labels[direction_col].to_numpy(dtype=float)
    classes = np.array(sorted(pd.Series(y_full).dropna().unique()))

    folds = purged_walk_forward_splits(len(feats), n_splits, horizon_bars,
                                        embargo_bars=embargo_bars, min_train_size=min_train_size)
    if not folds:
        return WalkForwardReport(horizon_name, horizon_bars, 0, n_splits, list(classes),
                                  *([float("nan")] * 6), note="Not enough rows for any valid fold.")

    all_y_true, all_proba_hgb, all_proba_logreg, all_proba_baseline = [], [], [], []
    baseline_accs = []
    n_run, n_skipped = 0, 0

    for i, fold in enumerate(folds):
        result = fit_predict_fold(
            X_full[fold.train_idx], y_full[fold.train_idx],
            X_full[fold.test_idx], y_full[fold.test_idx],
            classes, feature_cols, fold_index=i,
        )
        if result is None:
            n_skipped += 1
            continue
        n_run += 1
        all_y_true.append(result.y_true)
        all_proba_hgb.append(result.proba_hgb)
        all_proba_logreg.append(result.proba_logreg)
        all_proba_baseline.append(_uniform_baseline_proba(result.y_true, classes))
        baseline_accs.append(majority_class_baseline_accuracy(
            y_full[fold.train_idx][~np.isnan(y_full[fold.train_idx])], result.y_true))

    if n_run == 0:
        return WalkForwardReport(horizon_name, horizon_bars, 0, n_splits, list(classes),
                                  *([float("nan")] * 6), note="All folds skipped (insufficient valid rows).")

    y_true = np.concatenate(all_y_true)
    proba_hgb = np.concatenate(all_proba_hgb)
    proba_logreg = np.concatenate(all_proba_logreg)
    proba_baseline = np.concatenate(all_proba_baseline)

    report = WalkForwardReport(
        horizon_name=horizon_name, horizon_bars=horizon_bars,
        n_folds_run=n_run, n_folds_skipped=n_skipped, classes=list(classes),
        hgb_accuracy=accuracy_from_proba(y_true, proba_hgb, classes),
        logreg_accuracy=accuracy_from_proba(y_true, proba_logreg, classes),
        baseline_accuracy=float(np.mean(baseline_accs)),
        hgb_brier=brier_score_multiclass(y_true, proba_hgb, classes),
        logreg_brier=brier_score_multiclass(y_true, proba_logreg, classes),
        baseline_brier=brier_score_multiclass(y_true, proba_baseline, classes),
        n_test_rows_total=len(y_true),
        y_true=y_true, proba_hgb=proba_hgb,
    )
    if len(classes) >= 1 and 1 in classes:  # UP class, if present
        up_col = int(np.where(classes == 1)[0][0])
        report.hgb_reliability = reliability_table(y_true, proba_hgb[:, up_col], positive_class=1)
    return report


def print_report(report: WalkForwardReport) -> None:
    print(f"\n=== Walk-forward report: {report.horizon_name} ({report.horizon_bars} bars) ===")
    if report.note:
        print(f"  {report.note}")
        return
    print(f"  folds run: {report.n_folds_run}  (skipped: {report.n_folds_skipped})  "
          f"test rows: {report.n_test_rows_total}")
    print(f"  accuracy   -- HGB: {report.hgb_accuracy:.4f}  LogReg: {report.logreg_accuracy:.4f}  "
          f"majority-class baseline: {report.baseline_accuracy:.4f}")
    print(f"  brier (lower is better, 0=perfect) -- HGB: {report.hgb_brier:.4f}  "
          f"LogReg: {report.logreg_brier:.4f}  chance baseline: {report.baseline_brier:.4f}")
    if report.hgb_reliability:
        print("  HGB reliability (UP class): predicted vs. empirical frequency per bin:")
        for row in report.hgb_reliability:
            print(f"    {row['bin_range']}: n={row['n']:5d}  "
                  f"predicted={row['mean_predicted']:.3f}  actual={row['empirical_frequency']:.3f}")
