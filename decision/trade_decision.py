"""
Trade Decision Engine (spec sections 26-27, 40, 48): the final causal chain
turning fusion + entry quality + anomaly + structural obstacles + Monte
Carlo expiry selection + risk-manager state into one TradeDecision.

Fail-safe principle (section 48) is enforced here as an ordered sequence of
gates, EVERY ONE of which can force NO_TRADE on its own -- there is no path
where a high anomaly score or a risk-manager block gets overridden by a
strong directional signal. Each gate that fires is recorded in
reason_factors so a NO_TRADE decision is exactly as explainable as a trade.
"""

from __future__ import annotations

import time

from decision.trade_object import TradeDecision
from fusion.fusion import CALL, PUT, NO_TRADE
from risk.risk_manager import RiskManager, RiskState

# Thresholds are deliberately named constants, not magic numbers, and belong
# in config.yaml for anything meant to be tuned later -- kept as explicit
# defaults here so this function is independently testable without a full
# EngineConfig object.
DEFAULT_MIN_CONSENSUS = 0.35
DEFAULT_MAX_ANOMALY_SCORE = 0.97
DEFAULT_MIN_ENTRY_QUALITY = 0.45
DEFAULT_MAX_OBSTACLE_RISK = 0.75
DEFAULT_MAX_UNCERTAINTY = 0.9


def decide_trade(*, symbol: str, epoch: float, mode: str,
                  fusion_row: dict, entry_quality_row: dict, anomaly_row: dict,
                  obstacle_row: dict, expiry_selection, regime_row: dict,
                  risk_manager: RiskManager, risk_state: RiskState,
                  model_versions: dict,
                  min_consensus: float = DEFAULT_MIN_CONSENSUS,
                  max_anomaly_score: float = DEFAULT_MAX_ANOMALY_SCORE,
                  min_entry_quality: float = DEFAULT_MIN_ENTRY_QUALITY,
                  max_obstacle_risk: float = DEFAULT_MAX_OBSTACLE_RISK,
                  max_uncertainty: float = DEFAULT_MAX_UNCERTAINTY,
                  extra_snapshot: dict | None = None) -> TradeDecision:
    factors = dict(extra_snapshot or {})
    proposed = fusion_row.get("fusion_direction", NO_TRADE)
    consensus = fusion_row.get("consensus_strength", 0.0)
    factors["fusion_direction"] = proposed
    factors["consensus_strength"] = consensus

    def no_trade(reason: str) -> TradeDecision:
        return TradeDecision(symbol=symbol, epoch=epoch, mode=mode, direction=NO_TRADE,
                              reason=reason, reason_factors=factors,
                              consensus_strength=consensus,
                              regime_label=regime_row.get("regime_label", "UNKNOWN"),
                              regime_confidence=regime_row.get("regime_confidence", float("nan")),
                              entry_quality_score=entry_quality_row.get("entry_quality_score", float("nan")),
                              anomaly_score=anomaly_row.get("anomaly_score", float("nan")),
                              model_versions=model_versions)

    # Gate 1: fusion layer itself didn't propose a direction.
    if proposed == NO_TRADE or consensus < min_consensus:
        return no_trade(f"Fusion consensus too weak ({consensus:.3f} < {min_consensus}) or no direction proposed.")

    # Gate 1b: ensemble uncertainty (spec section 13) -- a DIFFERENT check
    # from consensus_strength: two sources could average to a confident lean
    # while the underlying opinions are actually split (high entropy). This
    # is the section 12 "one model at 0.91, three near 0.50" case, measured
    # explicitly rather than hoping agreement_fraction alone catches it.
    uncertainty = fusion_row.get("uncertainty_normalized", 0.0)
    factors["uncertainty_normalized"] = uncertainty
    if uncertainty > max_uncertainty:
        return no_trade(f"Ensemble uncertainty too high ({uncertainty:.3f} > {max_uncertainty}); "
                         f"evidence sources disagree too much to trust the consensus score alone.")

    # Gate 2: anomaly -- "the model must know when it doesn't know."
    anomaly_score = anomaly_row.get("anomaly_score", float("nan"))
    factors["anomaly_score"] = anomaly_score
    if anomaly_score != anomaly_score:  # NaN -- warm-up, not enough history yet
        return no_trade("Anomaly detector has insufficient history yet (warm-up period).")
    if anomaly_score > max_anomaly_score:
        return no_trade(f"Current market state is anomalous (score={anomaly_score:.3f} > {max_anomaly_score}); "
                         f"refusing to trust any directional signal here.")

    # Gate 3: disagreement between ML and statistical-analogue sources.
    if fusion_row.get("disagreement", 0.0) > 0:
        return no_trade("ML model and statistical analogue engine disagree on direction; not averaging past this.")

    # Gate 4: entry quality / late-entry exhaustion.
    eq_score = entry_quality_row.get("entry_quality_score", float("nan"))
    factors["entry_quality_score"] = eq_score
    if eq_score != eq_score or eq_score < min_entry_quality:
        return no_trade(f"Entry quality too poor ({eq_score}); direction may be right but this is a late/exhausted entry.")

    # Gate 5: structural obstacle in the proposed direction.
    obstacle_key = "obstacle_risk_call" if proposed == CALL else "obstacle_risk_put"
    obstacle_risk = obstacle_row.get(obstacle_key, 0.0)
    factors["obstacle_risk"] = obstacle_risk
    if obstacle_risk > max_obstacle_risk:
        return no_trade(f"Structural obstacle too close in the {proposed} direction (risk={obstacle_risk:.3f}).")

    # Gate 6: Monte Carlo expiry selection found nothing robust enough.
    if expiry_selection.selected_unit is None:
        return no_trade(f"No stable expiry region found. {expiry_selection.reason}")

    # Gate 7: risk manager -- daily loss / cooldown / concurrency limits.
    allowed, risk_reason = risk_manager.can_trade(risk_state, symbol, now=time.time())
    factors["risk_check"] = risk_reason
    if not allowed:
        return no_trade(f"Risk manager blocked trade: {risk_reason}")

    stake = risk_manager.next_stake(risk_state)
    reason = (f"{proposed} on {symbol}: fusion consensus={consensus:.3f}, regime={regime_row.get('regime_label')} "
              f"(conf={regime_row.get('regime_confidence', float('nan')):.3f}), entry_quality={eq_score:.3f}, "
              f"anomaly={anomaly_score:.3f}, obstacle_risk={obstacle_risk:.3f}, "
              f"expiry={expiry_selection.selected_count}{expiry_selection.selected_unit} "
              f"(~{expiry_selection.selected_expiry_seconds:.1f}s, prob_itm={expiry_selection.selected_prob_itm:.3f}, "
              f"plateau={expiry_selection.plateau_width_bars} candidates).")

    return TradeDecision(
        symbol=symbol, epoch=epoch, mode=mode, direction=proposed, reason=reason, reason_factors=factors,
        consensus_strength=consensus, regime_label=regime_row.get("regime_label", "UNKNOWN"),
        regime_confidence=regime_row.get("regime_confidence", float("nan")),
        entry_quality_score=eq_score, anomaly_score=anomaly_score, obstacle_risk=obstacle_risk,
        selected_expiry_unit=expiry_selection.selected_unit,
        selected_expiry_count=expiry_selection.selected_count,
        selected_expiry_seconds=expiry_selection.selected_expiry_seconds,
        selected_expiry_prob_itm=expiry_selection.selected_prob_itm,
        expiry_plateau_width=expiry_selection.plateau_width_bars,
        stake=stake, model_versions=model_versions,
    )
