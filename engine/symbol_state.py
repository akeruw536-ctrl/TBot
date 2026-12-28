"""
Per-symbol state carried across the pipeline loop (spec section 5).

`active_trade`, specifically, is what fixes the overlapping-trade bug spec
section 22 warns about: as long as it is set, the pipeline must refuse new
entries on this symbol (see engine/pipeline.py:step()) until the bar index
reaches `active_trade.expiry_bar_index` and the trade is settled -- a
decision can never be made as if the previous trade had already resolved
before its actual expiry.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from risk.risk_manager import RiskState


@dataclass
class ActiveTrade:
    symbol: str
    direction: str              # CALL / PUT
    entry_bar_index: int
    expiry_bar_index: int       # the bar index at which this trade settles
    entry_epoch: float
    stake: float


@dataclass
class SymbolState:
    symbol: str
    candles_by_tf: dict[str, pd.DataFrame]
    base_timeframe: str
    merged_feats: pd.DataFrame | None = None     # multi-timeframe-merged feature table
    regimes: pd.DataFrame | None = None
    stat_feats: pd.DataFrame | None = None
    anomaly: pd.DataFrame | None = None
    obstacles: pd.DataFrame | None = None
    active_trade: ActiveTrade | None = None
    risk_state: RiskState | None = None
