"""
Terminal Dashboard (spec section 41). Plain-text, dependency-free by
design -- a dashboard the engine can always render, on any machine, with no
extra install step, rather than depending on an optional library (rich,
curses) that might not be present in a given deployment.
"""

from __future__ import annotations

from decision.trade_object import TradeDecision
from risk.risk_manager import RiskState


def render_dashboard(mode: str, risk_state: RiskState, recent_decisions: list[TradeDecision],
                      calibration_summary: dict | None = None, max_recent: int = 10) -> str:
    lines = []
    lines.append("=" * 78)
    lines.append(f" DERIV DIRECTIONAL ENGINE -- mode={mode.upper()}")
    lines.append("=" * 78)
    lines.append(f" Balance: {risk_state.current_balance:.2f}  "
                  f"(session start: {risk_state.session_start_balance:.2f}, "
                  f"P&L: {risk_state.current_balance - risk_state.session_start_balance:+.2f})")
    lines.append(f" Trades today: {risk_state.trades_today}   "
                  f"Consecutive losses: {risk_state.consecutive_losses}   "
                  f"Halted: {risk_state.halted}" + (f" ({risk_state.halt_reason})" if risk_state.halted else ""))
    open_trades = ", ".join(f"{sym}:{n}" for sym, n in risk_state.open_trade_count_by_symbol.items() if n > 0)
    lines.append(f" Open trades: {open_trades or 'none'}")
    lines.append("-" * 78)

    if calibration_summary:
        if "brier_score" in calibration_summary:
            lines.append(f" Live calibration: n={calibration_summary['n']}  "
                          f"brier={calibration_summary['brier_score']:.4f}")
        else:
            lines.append(f" Live calibration: {calibration_summary.get('note', 'n/a')}")
        lines.append("-" * 78)

    lines.append(f" Recent decisions (most recent last, showing up to {max_recent}):")
    for d in recent_decisions[-max_recent:]:
        marker = "TRADE" if d.direction != "NO_TRADE" else "     "
        lines.append(f"  [{marker}] {d.symbol:8s} {d.direction:8s} "
                      f"consensus={d.consensus_strength:.2f} regime={d.regime_label:17s} "
                      f"anomaly={d.anomaly_score:.2f} -- {d.reason[:80]}")
    lines.append("=" * 78)
    return "\n".join(lines)


def render_symbol_intelligence(symbol: str, latest_decision: TradeDecision, price: float | None = None) -> str:
    """Per-symbol intelligence view (spec section 35): everything that went
    into the latest decision for ONE symbol, not just the final verdict --
    price/regime probabilities/structure/trend/momentum/volatility/model
    consensus+disagreement/entry quality/anomaly/Monte Carlo candidates/
    selected duration/final decision/trade state, read straight out of the
    same `reason_factors` immutable snapshot (engine/pipeline.py) that the
    JSONL log and `format_decision_block` also render -- one source of
    truth, three views of it (machine log, human log line, dashboard)."""
    rf = latest_decision.reason_factors or {}
    lines = []
    lines.append("=" * 78)
    lines.append(f" {symbol}  " + (f"price={price:.5f}" if price is not None else ""))
    lines.append("-" * 78)

    regime_probs = rf.get("regime_probabilities", {})
    regime_str = ", ".join(f"{k}={v:.2f}" for k, v in regime_probs.items() if isinstance(v, (int, float)))
    lines.append(f" Regime: {latest_decision.regime_label}  (confidence={latest_decision.regime_confidence:.2f})")
    if regime_str:
        lines.append(f"   probabilities: {regime_str}")

    evidence_states = rf.get("evidence_states", {})
    for name, state in evidence_states.items():
        lines.append(f" Evidence[{name:14s}] {state}")

    lines.append(f" Fusion: direction={rf.get('fusion_direction', 'n/a'):8s} "
                 f"consensus_strength={rf.get('consensus_strength', float('nan')):.3f}  "
                 f"uncertainty={rf.get('uncertainty_normalized', float('nan')):.3f} "
                 f"(model agreement/disagreement signal)")
    lines.append(f" Entry quality: {latest_decision.entry_quality_score:.3f}   "
                 f"Anomaly: {latest_decision.anomaly_score:.3f}   "
                 f"Obstacle risk: {latest_decision.obstacle_risk:.3f}")

    mc = rf.get("monte_carlo")
    if mc:
        lines.append(f" Monte Carlo ({mc['conditioning']}), candidate durations:")
        for c in mc["candidates"]:
            # target_hit/invalidation_hit are only computed for minute-bar
            # candidates (monte_carlo/conditional.py); tick/second
            # candidates (monte_carlo/tick_level.py, 2026-12-29) carry no
            # structural-barrier data, so both are shown as "n/a" there
            # rather than raising a KeyError.
            target_hit = c.get("prob_target_hit")
            invalidation_hit = c.get("prob_invalidation_hit")
            lines.append(f"   duration={c['count']:>4}{c['unit']:<1}  prob_itm_call={c['prob_itm_call']:.3f}  "
                         f"prob_itm_put={c['prob_itm_put']:.3f}  "
                         f"target_hit={'n/a' if target_hit is None else f'{target_hit:.3f}'}  "
                         f"invalidation_hit={'n/a' if invalidation_hit is None else f'{invalidation_hit:.3f}'}")
    else:
        lines.append(" Monte Carlo: not run (no directional candidate)")

    duration = (f"{latest_decision.selected_expiry_count}{latest_decision.selected_expiry_unit}"
                if latest_decision.selected_expiry_unit else "n/a")
    lines.append(f" FINAL DECISION: {latest_decision.direction}  "
                 f"duration={duration}  reason=\"{latest_decision.reason}\"")
    lines.append("=" * 78)
    return "\n".join(lines)
