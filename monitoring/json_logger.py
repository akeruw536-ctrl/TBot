"""
Structured JSON logging of every decision (spec section 42): one JSON
object per line (JSONL), written for EVERY TradeDecision regardless of
direction -- a NO_TRADE is logged exactly like a trade, per spec section 48
treating NO_TRADE as first-class, not a silent no-op.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from decision.trade_object import TradeDecision


class DecisionLogger:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def log(self, decision: TradeDecision) -> None:
        record = decision.to_dict()
        record["logged_at"] = datetime.now(timezone.utc).isoformat()
        with open(self.path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def read_all(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        with open(self.path) as f:
            return [json.loads(line) for line in f if line.strip()]


def format_decision_block(decision: TradeDecision) -> str:
    """Human-readable structured block (spec section 36): the EXACT
    [STATE]/[EVIDENCE]/[FUSION]/[ENTRY]/[MONTE_CARLO]/[DECISION] section
    layout the spec's example shows, built from the same `reason_factors`
    snapshot `DecisionLogger.log` already persists as JSON -- this is a
    second, human-facing RENDERING of the identical data, not a second
    source of truth. Used by the dashboard and by a human skimming logs;
    `DecisionLogger.log`'s JSONL output remains the machine-readable record
    other tooling (tests, the dashboard's own history view) reads back."""
    rf = decision.reason_factors or {}
    lines = []
    lines.append(f"[STATE] symbol={decision.symbol} epoch={decision.epoch} regime={rf.get('regime_probabilities', {})}")

    evidence_states = rf.get("evidence_states", {})
    ev_str = ", ".join(f"{k}={v}" for k, v in evidence_states.items()) if evidence_states else "n/a"
    lines.append(f"[EVIDENCE] {ev_str}")

    lines.append(f"[FUSION] direction={rf.get('fusion_direction', 'n/a')} "
                 f"consensus_strength={rf.get('consensus_strength', float('nan')):.3f} "
                 f"uncertainty={rf.get('uncertainty_normalized', float('nan')):.3f}")

    lines.append(f"[ENTRY] entry_quality={rf.get('entry_quality_score', float('nan')):.3f} "
                 f"anomaly_score={rf.get('anomaly_score', float('nan')):.3f} "
                 f"obstacle_risk={rf.get('obstacle_risk', float('nan')):.3f}")

    mc = rf.get("monte_carlo")
    if mc:
        best = mc["candidates"][0] if mc["candidates"] else {}
        lines.append(f"[MONTE_CARLO] conditioning={mc['conditioning']} n_candidates={len(mc['candidates'])} "
                     f"first_candidate={best.get('count', 'n/a')}{best.get('unit', '')} "
                     f"prob_itm={best.get('prob_itm_call' if decision.direction == 'CALL' else 'prob_itm_put', 'n/a')}")
    else:
        lines.append("[MONTE_CARLO] not run (no directional candidate)")

    duration = (f"{decision.selected_expiry_count}{decision.selected_expiry_unit}"
                if decision.selected_expiry_unit else "n/a")
    lines.append(f"[DECISION] {decision.direction} consensus_strength={decision.consensus_strength:.3f} "
                 f"duration={duration} reason=\"{decision.reason}\"")
    return "\n".join(lines)
