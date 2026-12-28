"""
Regime classifier: turns regime/detector.py's raw per-regime evidence scores
into a proper probability distribution (sums to 1, every regime gets some
mass) plus a hard label for convenience -- per spec section 10's explicit
requirement that the engine "assign probabilities rather than only hard
labels."

UNKNOWN is assigned whenever the underlying features aren't available yet
(warm-up) or evidence is too thin to trust any label -- never silently
defaulted to RANGE or any other regime, per spec section 19/48 ("the model
must know when 'I don't know'").
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime.detector import REGIMES, compute_regime_scores

MODEL_ID = "regime_heuristic_v1"


def classify_regime(feats: pd.DataFrame, temperature: float = 1.0,
                     min_evidence: float = 0.05) -> pd.DataFrame:
    """Returns a DataFrame with one probability column per regime, plus
    regime_label (argmax) and regime_confidence (that label's probability).
    Rows where the input feature set is incomplete (NaN in any required
    column) get regime_label="UNKNOWN" and NaN probabilities -- this
    classifier never guesses from a partial feature vector."""
    scores = compute_regime_scores(feats)

    # A row is only classifiable if detector.py had real (non-default-filled)
    # evidence to work with -- i.e. the underlying features weren't all
    # still in warm-up. We approximate that by requiring the SOURCE features
    # used in detector.py to be non-NaN, not just the already-filled scores.
    required_cols = ["adx", "di_diff", "structure_state", "vol_zscore_20"]
    available = [c for c in required_cols if c in feats.columns]
    has_evidence = feats[available].notna().all(axis=1) if available else pd.Series(False, index=feats.index)

    # Softmax over the evidence scores -> probability distribution.
    exp_scores = np.exp(scores.to_numpy() / max(temperature, 1e-6))
    probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    prob_df = pd.DataFrame(probs, columns=list(scores.columns), index=feats.index)

    total_evidence = scores.sum(axis=1)
    confident_enough = total_evidence > min_evidence

    label = prob_df.idxmax(axis=1)
    confidence = prob_df.max(axis=1)

    unknown_mask = ~(has_evidence & confident_enough)
    label = label.where(~unknown_mask, "UNKNOWN")
    confidence = confidence.where(~unknown_mask, np.nan)
    prob_df.loc[unknown_mask, :] = np.nan

    out = prob_df.copy()
    out["regime_label"] = label
    out["regime_confidence"] = confidence
    out["model_id"] = MODEL_ID
    return out
