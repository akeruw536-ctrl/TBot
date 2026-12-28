"""Trade Object (spec section 27): the single structured record produced by
every decision, whether it results in a trade or NO_TRADE. Logged in full
(monitoring/json_logger.py) regardless of outcome -- a NO_TRADE decision is
just as much a record of the engine's reasoning as an executed trade, and
spec section 48 requires NO_TRADE to be first-class, not an unlogged
no-op."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict


@dataclass
class TradeDecision:
    symbol: str
    epoch: float
    mode: str                      # research / paper / demo / live
    direction: str                 # CALL / PUT / NO_TRADE
    reason: str                    # human-readable explanation (spec section 40)
    reason_factors: dict = field(default_factory=dict)   # structured factor-by-factor breakdown

    consensus_strength: float = float("nan")
    regime_label: str = "UNKNOWN"
    regime_confidence: float = float("nan")
    entry_quality_score: float = float("nan")
    anomaly_score: float = float("nan")
    obstacle_risk: float = float("nan")

    selected_expiry_bars: int | None = None
    selected_expiry_prob_itm: float = float("nan")
    expiry_plateau_width: int = 0

    stake: float = 0.0
    model_versions: dict = field(default_factory=dict)
    decided_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)
