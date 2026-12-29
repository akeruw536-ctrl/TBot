"""
Tick-level Monte Carlo (2026-12-29): extends monte_carlo/conditional.py's
regime-conditioned block bootstrap down to tick and second granularity, so
duration candidates shorter than one 1-minute bar (the project's base
timeframe, and the finest granularity the ML model/feature pipeline/regime
classifier ever operate at) can still get a genuine, independently-derived
probability estimate -- rather than an approximation borrowed from the
1-minute model, which would be answering a different question (what happens
over a full bar) for a contract that resolves in a fraction of one.

WHY THIS EXISTS: a 10-tick or 30-second Rise/Fall contract settles long
before the next 1-minute candle closes, so nothing about the minute-bar
pipeline's probability estimate is actually informative about where price
will be at THAT tick/second boundary -- averaging compresses noise over a
much longer window than the question being asked. This module instead
bootstraps directly from the RECENT RAW TICK stream (app/live_runner.py
fetches and passes this in every cycle, same as it does 1-minute candles).

REGIME CONDITIONING AT TICK GRANULARITY: the regime classifier only ever
runs on 1-minute bars (its features -- structure/trend/volatility -- aren't
meaningfully defined tick-by-tick). Each tick is therefore labeled with the
regime of the 1-minute bar it falls inside (map_ticks_to_bar_regimes,
below), and the same contiguous-regime-block pooling monte_carlo/
conditional.py uses for bars is reused unchanged here for ticks -- it was
already written generically enough (see conditional.py's
contiguous_regime_blocks docstring) to need no modification.

SHARED, NOT DUPLICATED: the block-bootstrap sampling and the mean-
uncertainty correction (which fixed a real production incident -- every
trade compounding toward the longest configured horizon regardless of
whether the underlying drift estimate was statistically meaningful) are
imported from monte_carlo/conditional.py rather than reimplemented here.
That bug must not be reintroduced at a second granularity by two subtly
different copies of the same formula drifting apart over time.

"SECONDS" DURATIONS ARE EXPRESSED AS AN ESTIMATED TICK COUNT: Deriv's
synthetic indices do not tick at a perfectly fixed rate, so a 30-second
contract is modeled as round(30 / average_recent_inter_tick_interval)
ticks, using the ACTUAL measured spacing of the recent tick history handed
in -- not an assumed constant -- and bootstrapped exactly like a tick-count
candidate. This is an approximation (the real contract settles at a fixed
wall-clock time, not after a fixed number of ticks), but it is the
approximation closest to the truth available without a continuous-time
price model, and it only affects WHICH historical ticks get compounded
together, not the probability-estimation methodology itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from monte_carlo.conditional import (
    contiguous_regime_blocks, block_bootstrap_from_pool,
    mean_standard_error_of_pool, apply_mean_uncertainty_correction,
)


@dataclass
class TickLevelOutcome:
    unit: str                  # "t" (ticks) or "s" (seconds)
    count: int                 # the candidate's own unit count, e.g. 10 for "10 ticks"
    equivalent_ticks: int      # ticks actually compounded in the bootstrap (== count for unit="t")
    wall_clock_seconds: float  # estimated real-world duration, for cross-unit comparison
    prob_itm_call: float
    prob_itm_put: float
    median_path_return: float
    n_sims_used: int
    conditioning: str          # "regime_matched" or "unconditional_fallback"


def average_tick_interval_seconds(tick_epochs: np.ndarray) -> float:
    """Median spacing between consecutive ticks in the supplied history --
    used to convert a "seconds" duration candidate into an equivalent tick
    count. Median, not mean, so a handful of stalled/delayed ticks (a brief
    feed hiccup) don't skew the estimate the way an outlier would a mean."""
    if len(tick_epochs) < 2:
        return 2.0   # Deriv's synthetic indices tick roughly every ~2s; used only
                      # as a last-resort fallback when there isn't enough history yet.
    diffs = np.diff(np.asarray(tick_epochs, dtype=float))
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return 2.0
    return float(np.median(diffs))


def map_ticks_to_bar_regimes(tick_epochs: np.ndarray, bar_epochs: np.ndarray,
                              bar_regime_labels: np.ndarray) -> np.ndarray:
    """Labels each tick with the regime of the 1-minute bar it falls inside
    (bars are keyed by their START epoch, so a tick belongs to the latest
    bar whose epoch is <= the tick's own epoch). Ticks that arrive before
    the first available bar (should not normally happen -- bar history is
    always fetched further back than tick history -- but handled
    defensively) are labeled "UNKNOWN", which never matches a real regime
    name and so is simply excluded from every regime-matched pool, falling
    through to the unconditional fallback like any other insufficient-
    history case."""
    bar_epochs = np.asarray(bar_epochs, dtype=float)
    idx = np.searchsorted(bar_epochs, np.asarray(tick_epochs, dtype=float), side="right") - 1
    labels = np.full(len(tick_epochs), "UNKNOWN", dtype=object)
    valid = idx >= 0
    labels[valid] = np.asarray(bar_regime_labels, dtype=object)[idx[valid]]
    return labels


def simulate_tick_level_outcomes(tick_prices: np.ndarray, tick_epochs: np.ndarray,
                                  bar_epochs: np.ndarray, bar_regime_labels: np.ndarray,
                                  current_regime: str, direction: str,
                                  candidate_ticks: list[int], candidate_seconds: list[int],
                                  n_sims: int = 5000, block_size: int = 5, min_block_len: int = 50,
                                  seed: int | None = None) -> list[TickLevelOutcome]:
    """direction: "CALL" or "PUT". candidate_ticks: e.g. [5,6,7,8,9,10] (raw
    tick-count durations). candidate_seconds: e.g. [15,30] (wall-clock-
    second durations, converted to an equivalent tick count internally --
    see module docstring). Returns one TickLevelOutcome per candidate that
    had enough pooled tick history to bootstrap from; a candidate is simply
    omitted (not raised) if the pool is too small, same contract as
    monte_carlo/conditional.py's simulate_conditional_outcomes."""
    tick_prices = np.asarray(tick_prices, dtype=float)
    tick_epochs = np.asarray(tick_epochs, dtype=float)
    if len(tick_prices) < 2:
        return []

    tick_returns = np.diff(tick_prices) / tick_prices[:-1]
    # A return at index i is "the move FROM tick i TO tick i+1" -- label it
    # with the regime that was active when the move started (tick i), same
    # departing-state convention monte_carlo/conditional.py uses for bars.
    per_tick_regime = map_ticks_to_bar_regimes(tick_epochs[:-1], bar_epochs, bar_regime_labels)

    avg_interval = average_tick_interval_seconds(tick_epochs)

    rng_base = np.random.default_rng(seed)
    regime_blocks = contiguous_regime_blocks(tick_returns, per_tick_regime, current_regime, min_block_len)
    conditioning = "regime_matched"
    block_pool = regime_blocks
    if sum(len(b) for b in block_pool) < block_size * 10:
        finite = tick_returns[np.isfinite(tick_returns)]
        if len(finite) < block_size * 3:
            return []   # not enough tick history yet at all -- warm-up, not an error
        block_pool = [finite]
        conditioning = "unconditional_fallback"

    mean_standard_error = mean_standard_error_of_pool(block_pool, block_size)

    # (unit, candidate_count, equivalent_ticks) for every requested candidate.
    requests = [("t", c, c) for c in candidate_ticks]
    requests += [("s", c, max(1, round(c / avg_interval))) for c in candidate_seconds]

    results = []
    for unit, count, steps in requests:
        rng = np.random.default_rng(rng_base.integers(0, 2**31 - 1))
        try:
            paths = block_bootstrap_from_pool(block_pool, steps, n_sims, block_size, rng)
        except ValueError:
            continue
        paths = apply_mean_uncertainty_correction(paths, mean_standard_error, rng)
        cum_returns = np.cumprod(1.0 + paths, axis=1) - 1.0
        final_return = cum_returns[:, -1]

        wall_clock_seconds = float(count) if unit == "s" else float(steps) * avg_interval

        results.append(TickLevelOutcome(
            unit=unit, count=count, equivalent_ticks=steps, wall_clock_seconds=wall_clock_seconds,
            prob_itm_call=float((final_return > 0).mean()),
            prob_itm_put=float((final_return < 0).mean()),
            median_path_return=float(np.median(final_return)),
            n_sims_used=len(paths), conditioning=conditioning,
        ))
    return results
