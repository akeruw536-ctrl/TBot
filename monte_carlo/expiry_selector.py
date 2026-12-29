"""
Robust expiry selection (spec section 24): prefer a STABLE region of good
candidate durations, not just whichever single candidate happened to score
highest -- a lone spike at one duration surrounded by much worse neighbors is
more likely simulation noise than a real signal, while a plateau of good
scores across several adjacent durations is more likely to reflect a genuine
property of the current path distribution.

CROSS-UNIT DURATIONS (2026-12-29): candidates can now be ticks, seconds, or
minutes (engine/pipeline.py builds one merged list from monte_carlo/
tick_level.py's tick/second outcomes and monte_carlo/conditional.py's
minute-bar outcomes), so this module compares and ranks them by a single
common axis -- actual wall-clock seconds -- rather than assuming one
uniform "bars" unit the way it used to.

SELECTION RULE CHANGED FROM "highest confidence" TO "shortest that clears
the bar": candidates are sorted by wall_clock_seconds ascending, smoothed
the same way as before (to resist a lone noisy spike), and the FIRST
(shortest-duration) candidate whose smoothed probability clears min_prob is
chosen -- not the one with the single highest smoothed probability. Shorter
duration means less time-in-market and faster resolution per trade; picking
by argmax previously tended to gravitate toward the longest candidate
whenever a real (or borderline) directional edge was present, since
compounding naturally pushes probability further from 0.5 the longer the
horizon (monte_carlo/conditional.py's mean-uncertainty correction fixed the
SPURIOUS version of that pull, but a genuine edge still compounds the same
way) -- "shortest qualifying" sidesteps that tendency entirely rather than
only reducing it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DurationCandidateOutcome:
    """The common shape engine/pipeline.py reduces every Monte Carlo
    candidate (bar-level ConditionalExpiryOutcome or tick/second-level
    TickLevelOutcome) to before calling select_robust_expiry -- the one
    thing this module needs to know about a candidate, regardless of which
    simulator produced it."""
    unit: str                  # "t" (ticks), "s" (seconds), "m" (minutes)
    count: int                 # the candidate's own count, e.g. 10 for "10 ticks" / 3 for "3 minutes"
    wall_clock_seconds: float  # actual/estimated real-world duration -- the sort/comparison key
    prob_itm_call: float
    prob_itm_put: float
    # Structural-barrier probabilities (only ever populated for minute-bar
    # candidates from monte_carlo/conditional.py -- tick/second candidates
    # from monte_carlo/tick_level.py carry no barrier data; see that
    # module's docstring for why). None, not NaN, when not available, so
    # downstream logging/display code can tell "not computed" apart from
    # "computed as not-a-number".
    prob_target_hit: float | None = None
    prob_invalidation_hit: float | None = None


@dataclass
class ExpirySelection:
    selected_unit: str | None
    selected_count: int | None
    selected_expiry_seconds: float | None
    selected_prob_itm: float
    plateau_width_bars: int        # how many other candidates also score within `tolerance` of the chosen one
    all_candidates: list[DurationCandidateOutcome]
    reason: str


def select_robust_expiry(outcomes: list[DurationCandidateOutcome], direction: str,
                          min_prob: float = 0.52, tolerance: float = 0.03) -> ExpirySelection:
    """direction: "CALL" or "PUT". Sorts candidates by wall-clock duration
    ascending, scores each by its own prob_itm_{call,put}, re-scores by a
    SMOOTHED value (mean over itself and immediate neighbors in that sorted
    order) so an isolated spike loses to a genuine plateau, and selects the
    SHORTEST candidate whose smoothed probability clears `min_prob` -- not
    necessarily the one with the highest score (see module docstring)."""
    if not outcomes:
        return ExpirySelection(None, None, None, float("nan"), 0, [],
                                "No valid Monte Carlo outcomes for any candidate duration.")

    outcomes = sorted(outcomes, key=lambda o: o.wall_clock_seconds)
    probs = np.array([o.prob_itm_call if direction == "CALL" else o.prob_itm_put for o in outcomes])

    smoothed = probs.copy()
    for i in range(len(probs)):
        lo, hi = max(0, i - 1), min(len(probs), i + 2)
        smoothed[i] = probs[lo:hi].mean()

    qualifying = [i for i in range(len(probs)) if smoothed[i] >= min_prob]
    if not qualifying:
        best_i = int(np.argmax(smoothed))
        best = outcomes[best_i]
        return ExpirySelection(None, None, None, float(probs[best_i]), 0, outcomes,
                                f"Best candidate ({best.count}{best.unit}, ~{best.wall_clock_seconds:.1f}s) only "
                                f"reaches {probs[best_i]:.3f} probability, below min_prob={min_prob}. "
                                f"No duration recommended.")

    chosen_i = qualifying[0]   # shortest wall-clock duration that clears the bar
    chosen = outcomes[chosen_i]
    chosen_prob = float(probs[chosen_i])
    plateau_width = int(np.sum(np.abs(probs - chosen_prob) <= tolerance))

    return ExpirySelection(
        selected_unit=chosen.unit,
        selected_count=chosen.count,
        selected_expiry_seconds=chosen.wall_clock_seconds,
        selected_prob_itm=chosen_prob,
        plateau_width_bars=plateau_width,
        all_candidates=outcomes,
        reason=(f"Duration {chosen.count}{chosen.unit} (~{chosen.wall_clock_seconds:.1f}s) selected as the "
                f"shortest qualifying candidate: prob_itm={chosen_prob:.3f}, "
                f"{plateau_width}/{len(outcomes)} candidates within {tolerance} of this value (stability check)."),
    )
