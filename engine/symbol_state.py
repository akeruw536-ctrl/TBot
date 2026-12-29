"""
Per-symbol state carried across the pipeline loop (spec section 5).

`active_trade`, specifically, is what fixes the overlapping-trade bug spec
section 22 warns about: as long as it is set, the pipeline must refuse new
entries on this symbol (see engine/pipeline.py:step()) until the trade's
actual expiry arrives and the trade is settled -- a decision can never be
made as if the previous trade had already resolved before its actual
expiry.

SETTLEMENT IS EPOCH-BASED, NOT INDEX-BASED (bug found live on Railway,
2026-12-28): `entry_bar_index`/`expiry_bar_index` are kept only as
human-readable debug info (they're meaningful within a single persistent
array, e.g. app/pipeline_backtest.py's one-shot backtest). They are NOT
used to decide when a trade settles, because app/live_runner.py re-fetches
a fixed-size *rolling* window of the most recent candles from Deriv every
cycle -- the array's length (and therefore "the last index") stays roughly
constant forever once the window first fills, so an index that can only
grow by comparison (`t >= expiry_bar_index`) would almost never be reached
again. Two real trades (R_25, R_50) sat blocked as "active" for 2+ hours
with no settlement because of exactly this. `expiry_epoch` (wall-clock /
candle time) is stable across independently-refetched windows and is what
engine/pipeline.py:step() actually compares against and uses to locate the
entry/exit rows (by epoch, not position) when a trade settles.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from risk.risk_manager import RiskState


@dataclass
class ActiveTrade:
    symbol: str
    direction: str              # CALL / PUT
    entry_bar_index: int        # debug/display only -- NOT used for settlement (see module docstring)
    expiry_bar_index: int       # debug/display only -- NOT used for settlement (see module docstring)
    entry_epoch: float
    expiry_epoch: float         # authoritative: trade settles once a bar at/after this epoch arrives
    stake: float
    # Postgres `trades` row id for this open trade, set by app/live_runner.py
    # right after it inserts the row (so settlement can update that same
    # row rather than inserting a second one). None for research/backtest
    # callers that never persist to storage, and for any trade opened
    # before this field existed -- default keeps old persisted
    # ActiveTrade-shaped runtime_state rows loadable without a TypeError.
    trade_row_id: int | None = None
    # entry_price: carried directly on the trade (2026-12-29, tick/second
    # duration support) rather than re-derived later by locating entry_epoch
    # in a freshly-refetched candle window -- that lookup only works at
    # 1-minute-bar resolution, but a tick/second contract can now settle via
    # a live tick price fetched independent of any candle close (see
    # app/live_runner.py's fast settlement-poll path and engine/
    # pipeline.py's settle_active_trade()). None only for trades opened
    # before this field existed.
    entry_price: float | None = None
    # expiry_unit/expiry_count: "t" (ticks), "s" (seconds) or "m" (minutes)
    # plus the candidate's own count -- debug/display/audit only (mirrors
    # entry_bar_index/expiry_bar_index above); expiry_epoch remains the one
    # authoritative value settlement is actually checked against.
    expiry_unit: str = "m"
    expiry_count: int | None = None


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
