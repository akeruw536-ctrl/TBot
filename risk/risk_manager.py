"""
Risk Management (spec section 31). The single hardest, most explicit
constraint in the whole spec: "must not increase stake merely because the
previous trade lost." This module's stake sizing has NO PATH that reads the
previous trade's outcome at all -- not "reads it and chooses not to scale,"
but structurally incapable of it, because RiskManager.next_stake() takes no
loss-history argument. Combined with app/config.py's __post_init__ rejecting
allow_martingale=True outright, Martingale is blocked at two independent
layers: config can't even load with it enabled, and the one function that
decides stake size has nothing to scale from even if a future change were
made to try.

This module is a plain, synchronous state machine with no model/feature
dependency at all -- it only needs to know about trade outcomes and time,
which keeps it trivially testable and auditable on its own.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class RiskState:
    session_start_balance: float
    current_balance: float
    trades_today: int = 0
    consecutive_losses: int = 0
    open_trade_count_by_symbol: dict = field(default_factory=dict)
    cooldown_until: float | None = None  # unix epoch
    halted: bool = False
    halt_reason: str = ""


class RiskManager:
    def __init__(self, fixed_stake: float, max_daily_loss_fraction: float,
                 max_consecutive_losses: int, cooldown_seconds: float,
                 max_concurrent_trades_per_symbol: int, allow_martingale: bool = False):
        if allow_martingale:
            raise ValueError(
                "RiskManager will not be constructed with allow_martingale=True. "
                "This is enforced here in addition to app/config.py's loader check -- "
                "two independent places a config typo would have to defeat, not one."
            )
        self.fixed_stake = fixed_stake
        self.max_daily_loss_fraction = max_daily_loss_fraction
        self.max_consecutive_losses = max_consecutive_losses
        self.cooldown_seconds = cooldown_seconds
        self.max_concurrent_trades_per_symbol = max_concurrent_trades_per_symbol

    def next_stake(self, state: RiskState) -> float:
        """ALWAYS the configured fixed stake. No argument here carries any
        information about past trade outcomes -- there is nothing for this
        function to scale from, by construction, not merely by choice."""
        return self.fixed_stake

    def can_trade(self, state: RiskState, symbol: str, now: float | None = None) -> tuple[bool, str]:
        """Returns (allowed, reason). Checked immediately before every
        single trade decision, in addition to whatever the signal/fusion
        layer decided -- a good signal never overrides a risk block."""
        now = now if now is not None else time.time()

        if state.halted:
            return False, f"Trading halted: {state.halt_reason}"

        daily_loss = state.session_start_balance - state.current_balance
        if state.session_start_balance > 0:
            loss_fraction = daily_loss / state.session_start_balance
            if loss_fraction >= self.max_daily_loss_fraction:
                return False, (f"Max daily loss reached ({loss_fraction:.1%} >= "
                                f"{self.max_daily_loss_fraction:.1%})")

        if state.consecutive_losses >= self.max_consecutive_losses:
            if state.cooldown_until is not None and now < state.cooldown_until:
                remaining = state.cooldown_until - now
                return False, f"Cooldown active after {state.consecutive_losses} consecutive losses ({remaining:.0f}s remaining)"

        open_for_symbol = state.open_trade_count_by_symbol.get(symbol, 0)
        if open_for_symbol >= self.max_concurrent_trades_per_symbol:
            return False, f"Max concurrent trades for {symbol} reached ({open_for_symbol})"

        return True, "OK"

    def record_outcome(self, state: RiskState, symbol: str, won: bool, pnl: float,
                        now: float | None = None) -> RiskState:
        """Updates state after a trade settles. The ONLY place
        consecutive_losses changes -- and it is used solely to gate
        can_trade()'s cooldown check above, never to size the next stake."""
        now = now if now is not None else time.time()
        state.current_balance += pnl
        state.trades_today += 1
        state.open_trade_count_by_symbol[symbol] = max(0, state.open_trade_count_by_symbol.get(symbol, 0) - 1)

        if won:
            state.consecutive_losses = 0
            state.cooldown_until = None
        else:
            state.consecutive_losses += 1
            if state.consecutive_losses >= self.max_consecutive_losses:
                state.cooldown_until = now + self.cooldown_seconds

        daily_loss_fraction = ((state.session_start_balance - state.current_balance)
                                / state.session_start_balance) if state.session_start_balance > 0 else 0.0
        if daily_loss_fraction >= self.max_daily_loss_fraction:
            state.halted = True
            state.halt_reason = f"Max daily loss reached ({daily_loss_fraction:.1%})"

        return state

    def register_open_trade(self, state: RiskState, symbol: str) -> RiskState:
        state.open_trade_count_by_symbol[symbol] = state.open_trade_count_by_symbol.get(symbol, 0) + 1
        return state
