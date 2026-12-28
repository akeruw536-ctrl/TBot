"""
Uncertainty Engine (spec section 13): explicitly separates P(direction)
from uncertainty ABOUT P(direction) -- two different numbers that
`fuse_multi_evidence`'s `agreement_fraction` only partially captures.
Implemented via ensemble entropy, which has a clean interpretation (0 =
every source's weighted opinion points the same way, max = opinions are
evenly split across CALL/PUT/no-opinion) and needs no extra fitting or
historical data, unlike bootstrap-variance or conformal-prediction
approaches -- those are legitimate future upgrades (the architecture below
doesn't preclude them), but entropy over the SAME weighted evidence fusion
already uses is the simplest honest implementation that isn't a toy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from evidence.correlation import independence_weights, signed_score


def compute_ensemble_uncertainty(evidence_sources: dict[str, pd.DataFrame],
                                  correlation_window: int = 500) -> pd.DataFrame:
    """Returns entropy (0..log(3), higher = more uncertain) and its
    normalized 0..1 form, computed over the weighted probability mass each
    evidence source assigns to {CALL, PUT, NO_OPINION}."""
    names = list(evidence_sources.keys())
    idx = next(iter(evidence_sources.values())).index
    signed_scores = {name: signed_score(df) for name, df in evidence_sources.items()}
    weights_df = independence_weights(signed_scores, window=correlation_window)

    n = len(idx)
    call_mass = np.zeros(n)
    put_mass = np.zeros(n)
    no_opinion_mass = np.zeros(n)

    for name in names:
        ev = evidence_sources[name]
        direction = ev["direction"].to_numpy()
        confidence = ev["confidence"].fillna(0.0).to_numpy()
        has_opinion = ev["direction"].notna().to_numpy()
        w = weights_df[name].fillna(1.0).to_numpy()

        call_mass += np.where(has_opinion & (direction > 0), w * confidence, 0.0)
        put_mass += np.where(has_opinion & (direction < 0), w * confidence, 0.0)
        # "no opinion" mass = this source's weight that ISN'T spent on a
        # confident directional call (either no opinion, or low confidence).
        no_opinion_mass += np.where(has_opinion, w * (1.0 - confidence), w)

    total = call_mass + put_mass + no_opinion_mass
    p_call = np.divide(call_mass, total, out=np.full(n, 1 / 3), where=total > 0)
    p_put = np.divide(put_mass, total, out=np.full(n, 1 / 3), where=total > 0)
    p_none = np.divide(no_opinion_mass, total, out=np.full(n, 1 / 3), where=total > 0)

    probs = np.vstack([p_call, p_put, p_none]).T
    probs = np.clip(probs, 1e-9, 1.0)
    entropy = -np.sum(probs * np.log(probs), axis=1)
    max_entropy = np.log(3)

    return pd.DataFrame({
        "uncertainty_entropy": entropy,
        "uncertainty_normalized": entropy / max_entropy,
        "p_call_mass": p_call, "p_put_mass": p_put, "p_no_opinion_mass": p_none,
    }, index=idx)
