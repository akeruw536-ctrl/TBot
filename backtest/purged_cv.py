"""
Purged, embargoed walk-forward cross-validation.

Plain TimeSeriesSplit (train on [0, s), test on [s, e)) is NOT safe here
because our labels are FORWARD-LOOKING over h bars: a training row at index
s-1 has a label computed from bars up to (s-1)+h, which can fall INSIDE the
test window if h > 0. That row's label literally contains information from
the test period -- classic leakage via overlapping label horizons (the
problem purged/embargoed CV from the finance ML literature exists to fix).

The fix: before each test block, PURGE every training row whose label
window [t, t+h] overlaps the test block, and additionally EMBARGO a few
extra bars right after the test block from the next fold's training set (a
model fit using rows just after the test period can still indirectly leak
information about it via autocorrelated features). Both are applied purely
by index arithmetic on already-known horizon lengths -- no peeking at any
label or feature value is needed to compute them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Fold:
    train_idx: np.ndarray
    test_idx: np.ndarray


def purged_walk_forward_splits(n_rows: int, n_splits: int, horizon_bars: int,
                                embargo_bars: int | None = None,
                                min_train_size: int = 300) -> list[Fold]:
    """Expanding-window walk-forward splits: fold k trains on [0, test_start_k)
    minus a purge zone, and tests on [test_start_k, test_end_k).
    embargo_bars defaults to horizon_bars (a bar's features can be
    autocorrelated with recent price action for roughly as long as the
    label horizon itself)."""
    if embargo_bars is None:
        embargo_bars = horizon_bars
    if n_rows <= min_train_size + horizon_bars:
        return []

    usable = n_rows - horizon_bars  # rows past this have no valid label at all
    test_block = max((usable - min_train_size) // n_splits, 1)

    folds = []
    test_start = min_train_size
    for _ in range(n_splits):
        test_end = min(test_start + test_block, usable)
        if test_end <= test_start:
            break

        # Purge: drop any training row whose label window [t, t+h] reaches
        # into [test_start, test_end).
        purge_before = test_start - horizon_bars
        train_idx = np.arange(0, max(purge_before, 0))

        test_idx = np.arange(test_start, test_end)

        if len(train_idx) >= min_train_size and len(test_idx) > 0:
            folds.append(Fold(train_idx=train_idx, test_idx=test_idx))

        # Embargo: the next fold's training set must not resume immediately
        # after this test block either.
        test_start = test_end + embargo_bars

    return folds
