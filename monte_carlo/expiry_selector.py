"""
Robust expiry selection (spec section 24): prefer a STABLE region of good
candidate expiries, not just whichever single horizon happened to score
highest -- a lone spike at one horizon surrounded by much worse neighbors is
more likely simulation noise than a real signal, while a plateau of good
scores across several adjacent horizons is more likely to reflect a genuine
property of the current path distribution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from monte_carlo.engine import ExpiryOutcome


@dataclass
class ExpirySelection:
    selected_horizon_bars: int | None
    selected_prob_itm: float
    plateau_width_bars: int        # how many adjacent horizons also score within `tolerance` of the peak
    all_candidates: list[ExpiryOutcome]
    reason: str


def select_robust_expiry(outcomes: list[ExpiryOutcome], direction: str,
                          min_prob: float = 0.52, tolerance: float = 0.03) -> ExpirySelection:
    """direction: "CALL" or "PUT". Scores each candidate by its own
    prob_itm_{call,put}, then re-scores by a SMOOTHED value (mean over
    itself and immediate neighbors in the sorted horizon list) so an
    isolated spike loses to a genuine plateau, and finally requires the
    chosen horizon's raw probability to clear `min_prob` -- a smoothed score
    can still clear the bar even if every individual horizon is mediocre,
    so both checks matter."""
    if not outcomes:
        return ExpirySelection(None, float("nan"), 0, [], "No valid Monte Carlo outcomes for any candidate horizon.")

    outcomes = sorted(outcomes, key=lambda o: o.horizon_bars)
    prob_key = "prob_itm_call" if direction == "CALL" else "prob_itm_put"
    probs = np.array([getattr(o, prob_key) for o in outcomes])

    smoothed = probs.copy()
    for i in range(len(probs)):
        lo, hi = max(0, i - 1), min(len(probs), i + 2)
        smoothed[i] = probs[lo:hi].mean()

    best_i = int(np.argmax(smoothed))
    best_prob = probs[best_i]

    if best_prob < min_prob:
        return ExpirySelection(None, float(best_prob), 0, outcomes,
                                f"Best candidate expiry ({outcomes[best_i].horizon_bars} bars) only reaches "
                                f"{best_prob:.3f} probability, below min_prob={min_prob}. No expiry recommended.")

    plateau_width = int(np.sum(np.abs(probs - best_prob) <= tolerance))

    return ExpirySelection(
        selected_horizon_bars=outcomes[best_i].horizon_bars,
        selected_prob_itm=float(best_prob),
        plateau_width_bars=plateau_width,
        all_candidates=outcomes,
        reason=(f"Horizon {outcomes[best_i].horizon_bars} bars selected: prob_itm={best_prob:.3f}, "
                f"{plateau_width}/{len(outcomes)} candidates within {tolerance} of peak (stability check)."),
    )
