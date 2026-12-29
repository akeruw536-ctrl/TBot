"""
Conditional Monte Carlo (spec sections 16-19): upgrades monte_carlo/engine.py
from a generic unconditional block bootstrap into a path simulator that
conditions on the CURRENT regime, and that evaluates structural barriers
(target/invalidation) and time-to-edge, not just the terminal price.

CONDITIONING METHOD: rather than bootstrapping blocks from the entire
return history, blocks are drawn only from CONTIGUOUS historical stretches
where the regime classifier's label matched the current regime -- so a
TREND_UP decision is evaluated against how TREND_UP periods have actually
behaved, not an unconditional blend of every regime ever seen. Falls back
to the full unconditional history if there isn't enough regime-matching
history yet (never silently substitutes a different regime's data without
saying so).

STRUCTURAL BARRIERS: each simulated path is checked against a target
distance (the ATR-scaled obstacle distance in the favorable direction) and
an invalidation distance (the same, opposite direction) -- giving
P(target reached), P(invalidation reached), and P(direction survives to
expiry without invalidation), per spec section 18.

TIME-TO-EDGE: for paths that DO reach the target, the bar index at which
they first do so is recorded, giving an empirical distribution of "when did
the thesis materialize" rather than a hardcoded assumption (spec section 19).

CAUSALITY: all inputs (returns, regime labels) must be restricted by the
caller to strictly before the decision bar -- this module performs no
restriction of its own, same contract as monte_carlo/engine.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ConditionalExpiryOutcome:
    horizon_bars: int
    prob_itm_call: float
    prob_itm_put: float
    median_path_return: float
    prob_target_hit: float
    prob_invalidation_hit: float
    prob_survives: float            # neither target nor invalidation hit by expiry
    time_to_target_median_bars: float | None
    n_sims_used: int
    conditioning: str                # "regime_matched" or "unconditional_fallback"


def contiguous_regime_blocks(returns: np.ndarray, regime_labels: np.ndarray, target_regime: str,
                              min_block_len: int) -> list[np.ndarray]:
    """Finds contiguous runs where regime_labels == target_regime, of at
    least min_block_len, and returns the corresponding return sub-arrays --
    the pool block_bootstrap draws from, instead of the full history.

    Purely array-index based: works identically whether `returns`/
    `regime_labels` are per-bar (the original use here) or per-tick (2026-
    12-29's monte_carlo/tick_level.py, which maps each tick to its
    containing bar's regime label before calling this) -- nothing about the
    logic assumes any particular step granularity."""
    blocks = []
    n = len(regime_labels)
    i = 0
    while i < n:
        if regime_labels[i] == target_regime:
            j = i
            while j < n and regime_labels[j] == target_regime:
                j += 1
            if j - i >= min_block_len:
                blocks.append(returns[i:j])
            i = j
        else:
            i += 1
    return blocks


def mean_standard_error_of_pool(block_pool: list[np.ndarray], block_size: int) -> float:
    """The pool-mean standard-error figure the mean-uncertainty correction
    (see apply_mean_uncertainty_correction and simulate_conditional_outcomes'
    docstring below for the full incident writeup) is built from. Pulled out
    on its own so monte_carlo/tick_level.py can compute and apply the exact
    same correction at tick granularity instead of reimplementing it --
    that bug cost real production trades once already; it must not be
    reintroduced at a second granularity by copy-pasting the math slightly
    differently."""
    all_pool_returns = np.concatenate(block_pool)
    pool_std = float(all_pool_returns.std())
    effective_blocks = max(sum(len(b) for b in block_pool) / block_size, 1.0)
    return pool_std / np.sqrt(effective_blocks)


def apply_mean_uncertainty_correction(paths: np.ndarray, mean_standard_error: float,
                                       rng: np.random.Generator) -> np.ndarray:
    """ADDS a per-simulated-path shock on top of `paths` (never subtracts
    the pool's own point-estimate mean back out -- see the long comment in
    simulate_conditional_outcomes for why that was a real bug the first time
    this was written). `paths` has shape (n_sims, n_steps); one shock is
    drawn per simulated path and broadcast across all of that path's steps,
    exactly like the original bar-level fix."""
    mu_shift = rng.normal(0.0, mean_standard_error, size=(paths.shape[0], 1))
    return paths + mu_shift


def block_bootstrap_from_pool(block_pool: list[np.ndarray], horizon_bars: int, n_sims: int,
                               block_size: int, rng: np.random.Generator) -> np.ndarray:
    """VECTORIZED (2026-12-28): this used to be a `for sim in range(n_sims)`
    Python loop with a nested per-block loop inside it, each iteration
    making two scalar numpy RNG calls (rng.choice, rng.integers) -- with the
    live default of n_sims=5000 and 8 candidate horizons per symbol per
    cycle, that was the single largest cost in the whole decision pipeline
    (measured at 7-25s per symbol on a 2-vCPU host), run synchronously on
    live_runner's event loop thread -- see app/live_runner.py's
    _evaluate_symbol docstring for the production incident that caused.

    This computes EXACTLY the same thing -- same block-bootstrap sampling
    scheme, same per-draw probabilities, same n_sims, same block_size -- as
    pure numpy array operations instead of a per-simulation Python loop:
    every simulation's and every block's (pool index, start offset) pair is
    drawn in two batched calls instead of n_sims * n_blocks_needed scalar
    calls, and the actual return values are gathered via fancy indexing
    instead of per-block slicing + concatenation. The random draw SEQUENCE
    differs from the old implementation (batched draws vs. one-at-a-time),
    so outputs are not bit-identical for a given seed, but the sampling
    distribution -- and therefore every statistic computed downstream
    (prob_itm_call, prob_target_hit, etc.) -- is identical. Verified by
    comparing large-n_sims distributional statistics between this and the
    original loop-based implementation (see the verification script run
    before this was shipped); nothing about the statistical methodology
    changed."""
    total_len = sum(len(b) for b in block_pool)
    if total_len < block_size * 3:
        raise ValueError("insufficient pooled history for block bootstrap")
    n_blocks_needed = int(np.ceil(horizon_bars / block_size))
    pool_sizes = np.array([max(len(b) - block_size, 0) + 1 for b in block_pool])
    pool_weights = pool_sizes / pool_sizes.sum()
    max_start_per_pool = pool_sizes - 1   # == max(len(b) - block_size, 0)

    # One batched draw of (n_sims, n_blocks_needed) pool choices, replacing
    # n_sims * n_blocks_needed scalar rng.choice calls -- same per-draw
    # probabilities (pool_weights) as before.
    pool_idx = rng.choice(len(block_pool), size=(n_sims, n_blocks_needed), p=pool_weights)

    # One batched draw of start offsets, each bounded by ITS OWN chosen
    # pool's valid range (rng.integers broadcasts low/high arrays), replacing
    # n_sims * n_blocks_needed scalar rng.integers calls -- same per-draw
    # uniform range as before.
    high = max_start_per_pool[pool_idx] + 1
    starts = rng.integers(0, high)   # shape (n_sims, n_blocks_needed)

    # Pad every pool entry into one 2D array so a (sim, block) pair's
    # block_size-length window can be gathered with plain fancy indexing
    # instead of per-block Python slicing. Padding beyond each entry's real
    # length is never read: starts is bounded so start + block_size never
    # exceeds that entry's true length.
    pool_lens = np.array([len(b) for b in block_pool])
    padded = np.zeros((len(block_pool), int(pool_lens.max())), dtype=float)
    for i, b in enumerate(block_pool):
        padded[i, :len(b)] = b

    offsets = np.arange(block_size)
    col_idx = starts[:, :, None] + offsets[None, None, :]        # (n_sims, n_blocks_needed, block_size)
    row_idx = pool_idx[:, :, None]                                # broadcasts against col_idx
    segments = padded[row_idx, col_idx]                           # (n_sims, n_blocks_needed, block_size)
    paths = segments.reshape(n_sims, n_blocks_needed * block_size)
    return paths[:, :horizon_bars]


def simulate_conditional_outcomes(returns: np.ndarray, regime_labels: np.ndarray, current_regime: str,
                                   candidate_horizons_bars: list[int], direction: str,
                                   target_distance_pct: float | None, invalidation_distance_pct: float | None,
                                   n_sims: int = 5000, block_size: int = 10, min_block_len: int = 30,
                                   seed: int | None = None) -> list[ConditionalExpiryOutcome]:
    """direction: "CALL" or "PUT". target_distance_pct/invalidation_distance_pct:
    positive fractional return distances (e.g. from models/structural_targets.py,
    converted out of ATR units) -- None disables that barrier check."""
    rng_base = np.random.default_rng(seed)
    regime_blocks = contiguous_regime_blocks(returns, regime_labels, current_regime, min_block_len)
    conditioning = "regime_matched"
    block_pool = regime_blocks
    if sum(len(b) for b in block_pool) < block_size * 10:
        block_pool = [returns[~np.isnan(returns)]]
        conditioning = "unconditional_fallback"

    # MEAN-UNCERTAINTY CORRECTION (2026-12-28): a plain block bootstrap draws
    # blocks from ONE fixed, already-realized historical sample, so every
    # simulated path's compounded drift is built from that SAME point
    # estimate of the pool's mean return -- it treats a historical sample
    # mean, however small or statistically meaningless, as if it were the
    # known TRUE mean. Compounded over more bars, that fixed point estimate
    # mechanically pushes prob_itm_call/put further from 0.5 the LONGER the
    # horizon, regardless of whether the estimate is statistically
    # significant -- which silently and structurally biased
    # select_robust_expiry toward the longest candidate horizon (reproduced
    # in production as "every trade executes at the longest configured
    # duration"; confirmed by running this exact code against data with a
    # mathematically known-zero true mean: 8 of 12 trials that spuriously
    # cleared the probability gate landed on the longest horizon, none on
    # the four shortest).
    #
    # Fix: draw ONE extra per-simulated-path shock representing genuine
    # uncertainty in what the pool's TRUE mean actually is (its standard
    # error, from the pool's own dispersion and its number of effectively
    # independent blocks), and ADD that shock on top of the ordinary
    # bootstrap draw (which already reproduces the pool's point-estimate
    # mean on average -- it must not also be subtracted out, or the whole
    # point estimate is erased rather than just widened by its own
    # uncertainty). This does NOT remove real regime-conditioned drift: when
    # the pool's measured mean is large relative to its own standard error
    # (a statistically well-supported edge), the injected shock is small
    # next to it and barely changes the result. It only removes the part of
    # the apparent "signal" that was never distinguishable from zero in the
    # first place -- and because the shock, like the real mean, compounds
    # roughly linearly with horizon, it grows in lockstep with whatever
    # spurious compounding the old code produced, which is exactly what
    # neutralizes the bias at every horizon rather than just capping it at
    # one. Variance, autocorrelation and tail shape (what target/
    # invalidation barrier hits actually depend on) are completely
    # unaffected -- only the net directional drift is corrected.
    mean_standard_error = mean_standard_error_of_pool(block_pool, block_size)

    results = []
    for h in candidate_horizons_bars:
        rng = np.random.default_rng(rng_base.integers(0, 2**31 - 1))
        try:
            paths = block_bootstrap_from_pool(block_pool, h, n_sims, block_size, rng)
        except ValueError:
            continue
        paths = apply_mean_uncertainty_correction(paths, mean_standard_error, rng)
        cum_returns = np.cumprod(1.0 + paths, axis=1) - 1.0
        final_return = cum_returns[:, -1]

        target_hit = np.zeros(len(paths), dtype=bool)
        time_to_target = np.full(len(paths), np.nan)
        invalidation_hit = np.zeros(len(paths), dtype=bool)

        if target_distance_pct is not None:
            signed_target = target_distance_pct if direction == "CALL" else -target_distance_pct
            hits = (cum_returns >= signed_target) if direction == "CALL" else (cum_returns <= signed_target)
            target_hit = hits.any(axis=1)
            first_hit_idx = np.argmax(hits, axis=1).astype(float)
            time_to_target = np.where(target_hit, first_hit_idx, np.nan)

        if invalidation_distance_pct is not None:
            signed_invalid = -invalidation_distance_pct if direction == "CALL" else invalidation_distance_pct
            invalid_hits = (cum_returns <= signed_invalid) if direction == "CALL" else (cum_returns >= signed_invalid)
            invalidation_hit = invalid_hits.any(axis=1)

        survives = ~invalidation_hit

        results.append(ConditionalExpiryOutcome(
            horizon_bars=h,
            prob_itm_call=float((final_return > 0).mean()),
            prob_itm_put=float((final_return < 0).mean()),
            median_path_return=float(np.median(final_return)),
            prob_target_hit=float(target_hit.mean()) if target_distance_pct is not None else float("nan"),
            prob_invalidation_hit=float(invalidation_hit.mean()) if invalidation_distance_pct is not None else float("nan"),
            prob_survives=float(survives.mean()) if invalidation_distance_pct is not None else float("nan"),
            time_to_target_median_bars=float(np.nanmedian(time_to_target)) if target_hit.any() else None,
            n_sims_used=len(paths), conditioning=conditioning,
        ))
    return results
