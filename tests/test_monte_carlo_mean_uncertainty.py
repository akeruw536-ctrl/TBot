"""Regression test for the 2026-12-28 Monte Carlo duration-selection bias
incident ("why are all my trades 30 minutes").

Root cause: simulate_conditional_outcomes drew every simulated path from a
block bootstrap of ONE fixed, already-realized historical sample, treating
that sample's mean as if it were the known-true mean. Even an instrument
with a mathematically zero true drift shows a nonzero *sample* mean in any
finite pool purely from chance, and compounding that fixed point estimate
over more bars mechanically pushes prob_itm further from 0.5 the longer the
horizon -- regardless of whether the estimate was ever statistically
distinguishable from zero. In production this meant select_robust_expiry
almost always ended up picking the longest configured candidate horizon.

Confirmed before the fix: across 40 trials on synthetic, mathematically
zero-true-drift data, 12 trials spuriously cleared the probability gate --
8 of those 12 landed on the longest candidate horizon (30 bars), zero on
the four shortest.

Fix: inject a per-simulated-path random shock representing genuine
parameter uncertainty in the pool's mean (drawn from its own standard
error), ADDED ON TOP OF the ordinary bootstrap draw (never subtracted from
it -- an earlier draft of this fix wrongly subtracted the point estimate
back out, which erased real drift signal entirely; see
test_fix_does_not_erase_a_genuine_drift_signal below, which exists
specifically to catch a regression of that kind).
"""
from __future__ import annotations

import numpy as np
from collections import Counter

from monte_carlo.conditional import simulate_conditional_outcomes
from monte_carlo.expiry_selector import DurationCandidateOutcome, select_robust_expiry

_CANDIDATE_HORIZONS = [1, 2, 3, 5, 10, 15, 20, 30]


def _as_duration_candidates(outcomes):
    """select_robust_expiry now compares candidates by wall-clock seconds
    across ticks/seconds/minutes (2026-12-29); this test only exercises
    minute-bar outcomes, so each bar is exactly 60 wall-clock seconds."""
    return [DurationCandidateOutcome(unit="m", count=o.horizon_bars, wall_clock_seconds=float(o.horizon_bars * 60),
                                      prob_itm_call=o.prob_itm_call, prob_itm_put=o.prob_itm_put)
            for o in outcomes]


def test_zero_true_drift_does_not_systematically_select_longest_horizon():
    """With mathematically zero true drift, trials that do clear the gate
    must not pile up on the single longest candidate horizon -- that pileup
    was the signature of the bug."""
    tally = Counter()
    cleared = 0
    for trial_seed in range(40):
        rng = np.random.default_rng(trial_seed)
        returns = rng.normal(0.0, 0.0015, size=2000)
        regime_labels = np.array(["TREND_UP"] * 2000)
        direction = "CALL" if trial_seed % 2 == 0 else "PUT"
        outcomes = simulate_conditional_outcomes(
            returns, regime_labels, "TREND_UP", _CANDIDATE_HORIZONS,
            direction=direction, target_distance_pct=None,
            invalidation_distance_pct=None, n_sims=5000, block_size=10,
            min_block_len=30, seed=trial_seed + 1000,
        )
        sel = select_robust_expiry(_as_duration_candidates(outcomes), direction)
        if sel.selected_count is not None:
            cleared += 1
            tally[sel.selected_count] += 1

    longest = max(_CANDIDATE_HORIZONS)
    # Before the fix: 8 of 12 cleared trials landed on the longest horizon.
    # The fix must not reproduce that concentration.
    assert tally.get(longest, 0) <= max(1, cleared // 2)


def test_fix_does_not_erase_a_genuine_drift_signal():
    """A pool whose mean is many standard errors from zero (a real,
    well-estimated edge) must still clear the probability gate routinely.
    This guards against the specific regression of subtracting the point
    estimate back out instead of only adding uncertainty on top of it."""
    cleared = 0
    for trial_seed in range(20):
        rng = np.random.default_rng(trial_seed + 5000)
        returns = rng.normal(0.0012, 0.0015, size=2000)  # z ~ 11
        regime_labels = np.array(["TREND_UP"] * 2000)
        outcomes = simulate_conditional_outcomes(
            returns, regime_labels, "TREND_UP", _CANDIDATE_HORIZONS,
            direction="CALL", target_distance_pct=None,
            invalidation_distance_pct=None, n_sims=5000, block_size=10,
            min_block_len=30, seed=trial_seed + 6000,
        )
        sel = select_robust_expiry(_as_duration_candidates(outcomes), "CALL")
        if sel.selected_count is not None:
            cleared += 1

    assert cleared >= 15  # a genuine strong edge must not be suppressed
