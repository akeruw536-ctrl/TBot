"""
Standardized evidence-engine output (spec section 6, 11): every independent
evidence source returns the SAME shape, so fusion can treat them uniformly
instead of each engine inventing its own ad-hoc interface.

direction:   -1 (bearish/PUT), 0 (no lean), +1 (bullish/CALL). NaN = this
             engine has nothing to say right now (warm-up, degenerate
             inputs at this timeframe, etc.) -- never silently coerced to 0,
             since "no opinion" and "neutral opinion" are different things
             and fusion needs to tell them apart.
confidence:  0..1, this engine's own belief in `direction` (NOT yet
             regime/reliability adjusted -- that happens in fusion).
strength:    0..1, magnitude of the underlying signal independent of
             confidence (e.g. how strong the trend is, not how sure the
             engine is about reading it) -- kept separate because a strong
             but noisy signal and a weak but clean one are different
             things fusion should be able to tell apart.
state:       short string describing the engine's internal state label
             (e.g. "STRONG_UPTREND", "COMPRESSED", "NEUTRAL") for logging.
"""

from __future__ import annotations

import pandas as pd

EVIDENCE_COLUMNS = ["direction", "confidence", "strength", "state"]


def empty_evidence(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame({"direction": float("nan"), "confidence": 0.0,
                          "strength": 0.0, "state": "UNKNOWN"}, index=index)
