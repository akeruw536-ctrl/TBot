"""
Signal Fusion Engine (spec sections 15-16).

Explicit, repeated spec requirement: fusion must NOT simply vote. Five
correlated indicators are not five independent confirmations. Three
genuine, partially-independent sources of evidence feed this module:

  1. ML model probabilities (models/ml.py)       -- learned from the full
     feature set directly.
  2. Statistical analogue output (models/statistical.py) -- a k-NN lookup
     over a SUBSET of the same feature space. Correlated with (1) by
     construction (same underlying market state), so it is NOT treated as
     an independent vote -- it acts as a corroboration/contradiction check
     on the ML signal's direction, weighted down relative to a genuinely
     separate source.
  3. Regime classification (regime/classifier.py) -- derived from
     structure/trend/volatility features that are a SUBSET of what the ML
     model already saw. For the same reason, regime is NOT a fourth vote;
     it is used as a COMPATIBILITY GATE (does this regime historically make
     directional continuation more or less likely at all) that scales
     confidence up or down, and as the source of regime_confidence itself
     being folded into the uncertainty estimate.

Disagreement between the ML signal and the statistical analogue signal
pushes the result toward NO_TRADE rather than being averaged away, because
averaging two disagreeing estimates into a mediocre-confidence number would
hide exactly the situation (section 19: "the model must know when 'I don't
know'") that should produce NO_TRADE.

This module operates purely on already-computed model OUTPUTS (probability
columns), never on raw features -- it has no way to leak, since it performs
no new learning and reads no future information; its only inputs are things
computed earlier in the pipeline for the SAME row.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from evidence.correlation import independence_weights, signed_score

CALL, PUT, NO_TRADE = "CALL", "PUT", "NO_TRADE"

# Regime compatibility: how much a regime's own state supports treating a
# directional ML signal at face value (1.0) vs. discounting it (<1.0) vs.
# actively distrusting it (<0.5). This is a declared prior, not fit to any
# data -- it encodes the project's stated domain view (section 10) that
# e.g. a BREAKOUT_FAILURE or high-volatility/anomalous regime is exactly
# when directional signals are least trustworthy, and should itself be
# revisited once enough labeled regime history exists to test it (section
# 57's "which models work in which regime").
REGIME_COMPATIBILITY = {
    "TREND_UP": 1.0, "TREND_DOWN": 1.0,
    "BREAKOUT": 0.85, "EXPANSION": 0.8,
    "RANGE": 0.6, "COMPRESSION": 0.55,
    "HIGH_VOLATILITY": 0.5, "LOW_VOLATILITY": 0.75,
    "BREAKOUT_FAILURE": 0.35, "REVERSAL": 0.5, "TRANSITION": 0.6,
    "UNKNOWN": 0.0,
}


@dataclass
class FusionWeights:
    """Reliability weights for each source, meant to be set from actual
    out-of-sample performance (e.g. 1 - normalized Brier score from
    backtest/walkforward.py) rather than left at a fixed default forever --
    a source with no demonstrated skill should not get equal say just
    because it exists."""
    ml_weight: float = 1.0
    analogue_weight: float = 0.4   # discounted: correlated with the ML features


def fuse_signals(ml_p_up: pd.Series, ml_p_down: pd.Series,
                  analogue_mean_outcome: pd.Series, analogue_agreement: pd.Series,
                  analogue_count: pd.Series,
                  regime_label: pd.Series, regime_confidence: pd.Series,
                  weights: FusionWeights = FusionWeights(),
                  min_analogue_count: int = 5) -> pd.DataFrame:
    """Returns one row per input row: call_score, put_score, consensus_strength,
    disagreement, regime_multiplier, direction (CALL/PUT/NO_TRADE -- this is
    the fusion layer's OWN threshold-free lean; entry-quality/anomaly/
    decision layers downstream decide whether to actually act on it)."""
    n = len(ml_p_up)
    idx = ml_p_up.index

    ml_direction = np.sign(ml_p_up.to_numpy() - ml_p_down.to_numpy())
    ml_strength = np.abs(ml_p_up.to_numpy() - ml_p_down.to_numpy())  # 0..1

    has_analogue = (analogue_count.to_numpy() >= min_analogue_count) & analogue_mean_outcome.notna().to_numpy()
    analogue_direction = np.where(has_analogue, np.sign(analogue_mean_outcome.to_numpy()), 0.0)
    analogue_strength = np.where(has_analogue, analogue_agreement.fillna(0.0).to_numpy(), 0.0)
    # agreement is in [0, 1] already centered around 0.5-for-coin-flip; rescale
    # so "all analogues agree" (1.0) means strong, "half agree" (0.5) means ~0.
    analogue_strength = np.clip((analogue_strength - 0.5) * 2.0, 0.0, 1.0)

    agree = (ml_direction != 0) & (analogue_direction != 0) & (ml_direction == analogue_direction)
    disagree = (ml_direction != 0) & (analogue_direction != 0) & (ml_direction != analogue_direction)

    combined_direction = ml_direction.copy()
    combined_strength = weights.ml_weight * ml_strength
    # Corroboration: analogue agreeing nudges confidence UP a bounded amount.
    combined_strength = np.where(agree, combined_strength + weights.analogue_weight * analogue_strength * 0.5,
                                  combined_strength)
    # Contradiction: analogue disagreeing pulls confidence DOWN sharply --
    # this is the "don't average away a genuine disagreement" rule.
    combined_strength = np.where(disagree, combined_strength * 0.3, combined_strength)
    disagreement_flag = disagree.astype(float)

    regime_mult = regime_label.map(REGIME_COMPATIBILITY).fillna(0.3).to_numpy()
    # Low regime_confidence (the classifier itself is unsure) also discounts
    # everything downstream of it -- an unsure regime read should never
    # fully license a confident directional call.
    regime_conf = regime_confidence.fillna(0.0).to_numpy()
    regime_mult = regime_mult * (0.5 + 0.5 * np.clip(regime_conf * 3, 0, 1))

    final_strength = np.clip(combined_strength * regime_mult, 0.0, 1.0)

    call_score = np.where(combined_direction > 0, final_strength, 0.0)
    put_score = np.where(combined_direction < 0, final_strength, 0.0)

    direction = np.full(n, NO_TRADE, dtype=object)
    direction = np.where(call_score > put_score, CALL, direction)
    direction = np.where(put_score > call_score, PUT, direction)
    direction = np.where((call_score == 0) & (put_score == 0), NO_TRADE, direction)

    return pd.DataFrame({
        "call_score": call_score, "put_score": put_score,
        "consensus_strength": final_strength,
        "disagreement": disagreement_flag,
        "regime_multiplier": regime_mult,
        "fusion_direction": direction,
    }, index=idx)


def fuse_multi_evidence(evidence_sources: dict[str, pd.DataFrame], volatility_evidence: pd.DataFrame,
                         regime_label: pd.Series, regime_confidence: pd.Series,
                         correlation_window: int = 500, min_agreement_fraction: float = 0.4
                         ) -> pd.DataFrame:
    """Upgraded primary fusion entrypoint (spec sections 11-12): combines an
    ARBITRARY NUMBER of standardized evidence sources (evidence/*.py --
    structure, trend, momentum, price-action, statistical analogue, ML
    probabilities all produce the same {direction, confidence, strength}
    shape) rather than the two-source special case in fuse_signals() above
    (kept for backward compatibility with earlier code, not used by new
    callers).

    Each source's contribution is weighted by its CURRENT rolling
    independence from the others (evidence/correlation.py) -- a source
    that's 90% correlated with two others right now contributes roughly a
    third of an independent source's weight, automatically, without needing
    a hand-tuned "this source is redundant" rule.

    Disagreement is measured as the weighted AGREEMENT FRACTION (how much of
    the total weight sits behind the majority direction) -- spec section
    12's explicit example of "one model at 0.91, three near 0.50" needing to
    become NO_TRADE even though the single best model looks confident is
    handled here: low agreement_fraction caps consensus_strength directly,
    it cannot be rescued by one outlier's high confidence.
    """
    names = list(evidence_sources.keys())
    idx = next(iter(evidence_sources.values())).index
    n = len(idx)

    signed_scores = {name: signed_score(df) for name, df in evidence_sources.items()}
    weights_df = independence_weights(signed_scores, window=correlation_window)

    directions = np.vstack([evidence_sources[name]["direction"].fillna(0.0).to_numpy() for name in names])
    confidences = np.vstack([evidence_sources[name]["confidence"].fillna(0.0).to_numpy() for name in names])
    weights = np.vstack([weights_df[name].fillna(1.0).to_numpy() for name in names])
    had_opinion = np.vstack([evidence_sources[name]["direction"].notna().to_numpy() for name in names])

    effective_weight = weights * confidences * had_opinion
    weight_sum = effective_weight.sum(axis=0)
    weighted_dir_sum = (effective_weight * directions).sum(axis=0)

    net_lean = np.divide(weighted_dir_sum, weight_sum, out=np.zeros(n), where=weight_sum > 0)
    direction = np.sign(net_lean)

    # Agreement fraction: of the weight that HAS an opinion, how much sits
    # behind the majority direction -- not "how many sources," "how much
    # weight," so a handful of near-independent sources agreeing outweighs
    # many correlated ones agreeing.
    agreeing_weight = np.where(directions == direction, effective_weight, 0.0).sum(axis=0)
    agreement_fraction = np.divide(agreeing_weight, weight_sum, out=np.zeros(n), where=weight_sum > 0)

    raw_strength = np.clip(np.abs(net_lean), 0.0, 1.0)
    # Low agreement caps strength directly and multiplicatively -- a single
    # outlier-confident source cannot push this back up (spec section 12).
    consensus_strength = raw_strength * np.clip(
        (agreement_fraction - min_agreement_fraction) / (1.0 - min_agreement_fraction), 0.0, 1.0)

    suitability = volatility_evidence.get("suitability", pd.Series(1.0, index=idx)).fillna(0.5).to_numpy()
    regime_mult = regime_label.map(REGIME_COMPATIBILITY).fillna(0.3).to_numpy()
    regime_conf = regime_confidence.fillna(0.0).to_numpy()
    regime_mult = regime_mult * (0.5 + 0.5 * np.clip(regime_conf * 3, 0, 1))

    final_strength = np.clip(consensus_strength * suitability * regime_mult, 0.0, 1.0)

    call_score = np.where(direction > 0, final_strength, 0.0)
    put_score = np.where(direction < 0, final_strength, 0.0)
    fusion_direction = np.full(n, NO_TRADE, dtype=object)
    fusion_direction = np.where(call_score > put_score, CALL, fusion_direction)
    fusion_direction = np.where(put_score > call_score, PUT, fusion_direction)

    return pd.DataFrame({
        "call_score": call_score, "put_score": put_score,
        "consensus_strength": final_strength,
        "agreement_fraction": agreement_fraction,
        "disagreement": (1.0 - agreement_fraction),
        "volatility_suitability": suitability,
        "regime_multiplier": regime_mult,
        "fusion_direction": fusion_direction,
        **{f"weight__{name}": weights_df[name].to_numpy() for name in names},
    }, index=idx)
