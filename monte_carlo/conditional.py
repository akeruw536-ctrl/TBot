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


def _contiguous_regime_blocks(returns: np.ndarray, regime_labels: np.ndarray, target_regime: str,
                               min_block_len: int) -> list[np.ndarray]:
    """Finds contiguous runs where regime_labels == target_regime, of at
    least min_block_len, and returns the corresponding return sub-arrays --
    the pool block_bootstrap draws from, instead of the full history."""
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


def _block_bootstrap_from_pool(block_pool: list[np.ndarray], horizon_bars: int, n_sims: int,
                                block_size: int, rng: np.random.Generator) -> np.ndarray:
    total_len = sum(len(b) for b in block_pool)
    if total_len < block_size * 3:
        raise ValueError("insufficient pooled history for block bootstrap")
    n_blocks_needed = int(np.ceil(horizon_bars / block_size))
    paths = np.empty((n_sims, n_blocks_needed * block_size))
    pool_sizes = np.array([max(len(b) - block_size, 0) + 1 for b in block_pool])
    pool_weights = pool_sizes / pool_sizes.sum()
    for sim in range(n_sims):
        segments = []
        for _ in range(n_blocks_needed):
            pool_idx = rng.choice(len(block_pool), p=pool_weights)
            chosen = block_pool[pool_idx]
            max_start = max(len(chosen) - block_size, 0)
            start = rng.integers(0, max_start + 1)
            segments.append(chosen[start:start + block_size])
        paths[sim] = np.concatenate(segments)[:n_blocks_needed * block_size]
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
    regime_blocks = _contiguous_regime_blocks(returns, regime_labels, current_regime, min_block_len)
    conditioning = "regime_matched"
    block_pool = regime_blocks
    if sum(len(b) for b in block_pool) < block_size * 10:
        block_pool = [returns[~np.isnan(returns)]]
        conditioning = "unconditional_fallback"

    results = []
    for h in candidate_horizons_bars:
        rng = np.random.default_rng(rng_base.integers(0, 2**31 - 1))
        try:
            paths = _block_bootstrap_from_pool(block_pool, h, n_sims, block_size, rng)
        except ValueError:
            continue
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
