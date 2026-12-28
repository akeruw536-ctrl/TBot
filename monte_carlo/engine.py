"""
Monte Carlo Expiry Engine (spec sections 20-24).

EXPLICIT SCOPE PER SPEC: this engine does NOT decide direction -- that's
already been decided by fusion/decision. Its only job is: given a direction
has been proposed, which candidate expiry horizon gives the most ROBUST
(not merely highest point-probability) chance of that direction having
played out.

Per spec section 23, this must NOT assume Normal(mean, std) path behavior
-- synthetic-index and real market returns show volatility clustering and
serial dependence that a plain Gaussian walk erases. This uses BLOCK
BOOTSTRAP: resampling contiguous blocks of HISTORICAL returns (not i.i.d.
single-bar returns) to build simulated forward paths, which preserves
short-range autocorrelation and vol-clustering structure that the actual
historical data exhibits, whatever that structure happens to be.

CAUSALITY: the bootstrap source is always strictly the return history
STRICTLY BEFORE the current decision bar -- never returns from the
simulated future, and never the full dataset regardless of decision time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ExpiryOutcome:
    horizon_bars: int
    prob_itm_call: float     # P(simulated path ends above current price)
    prob_itm_put: float      # P(simulated path ends below current price)
    median_path_return: float
    return_p10: float
    return_p90: float
    max_drawup_median: float
    max_drawdown_median: float


def block_bootstrap_paths(historical_returns: np.ndarray, horizon_bars: int,
                           n_sims: int, block_size: int = 10,
                           rng: np.random.Generator | None = None) -> np.ndarray:
    """Returns an (n_sims, horizon_bars) array of simulated per-bar log-ish
    simple returns, built by concatenating randomly-sampled contiguous
    blocks drawn (with replacement) from `historical_returns`. `
    historical_returns` must already be restricted by the caller to data
    strictly before the decision point -- this function has no concept of
    "now" and will happily leak if handed future returns."""
    rng = rng or np.random.default_rng()
    hist = historical_returns[~np.isnan(historical_returns)]
    if len(hist) < block_size * 3:
        raise ValueError(f"not enough historical returns ({len(hist)}) for block_size={block_size}")

    n_blocks_needed = int(np.ceil(horizon_bars / block_size))
    max_start = len(hist) - block_size
    paths = np.empty((n_sims, n_blocks_needed * block_size))
    for sim in range(n_sims):
        starts = rng.integers(0, max_start + 1, size=n_blocks_needed)
        blocks = [hist[s:s + block_size] for s in starts]
        paths[sim] = np.concatenate(blocks)
    return paths[:, :horizon_bars]


def simulate_expiry_outcomes(historical_returns: np.ndarray, candidate_horizons_bars: list[int],
                              n_sims: int = 5000, block_size: int = 10,
                              seed: int | None = None) -> list[ExpiryOutcome]:
    """One block-bootstrap run per candidate horizon. Uses the SAME random
    seed base across horizons (seed + horizon) purely for reproducibility in
    tests/logging, not for any statistical reason."""
    rng_base = np.random.default_rng(seed)
    results = []
    for h in candidate_horizons_bars:
        rng = np.random.default_rng(rng_base.integers(0, 2**31 - 1))
        try:
            paths = block_bootstrap_paths(historical_returns, h, n_sims, block_size, rng=rng)
        except ValueError:
            continue
        cum_returns = np.cumprod(1.0 + paths, axis=1) - 1.0
        final_return = cum_returns[:, -1]
        running_max = np.maximum.accumulate(cum_returns, axis=1)
        running_min = np.minimum.accumulate(cum_returns, axis=1)
        drawup = running_max[:, -1]       # best point reached, as a running max of cumulative return
        drawdown = running_min[:, -1]

        results.append(ExpiryOutcome(
            horizon_bars=h,
            prob_itm_call=float((final_return > 0).mean()),
            prob_itm_put=float((final_return < 0).mean()),
            median_path_return=float(np.median(final_return)),
            return_p10=float(np.percentile(final_return, 10)),
            return_p90=float(np.percentile(final_return, 90)),
            max_drawup_median=float(np.median(drawup)),
            max_drawdown_median=float(np.median(drawdown)),
        ))
    return results
