"""
Risk Management (spec section 31).

UPDATE: this module originally made Martingale staking structurally
impossible -- `next_stake()` took no loss-history argument at all, and both
this file's constructor and app/config.py's loader independently refused
to run with `allow_martingale=True`. That was by design, built against the
account owner's own original spec: "must not increase stake merely because
the previous trade lost."

Both blocks have been removed at the account owner's explicit instruction,
to enable Martingale staking for this deployment: stake scales by
`martingale_factor` for every consecutive loss, resetting to the fixed base
stake either on a win or after `martingale_level` consecutive losses
without one (a "cycle," so stake doesn't grow unbounded). This is tracked
in `RiskState.martingale_streak`, a SEPARATE counter from
`RiskState.consecutive_losses` -- the latter still drives the pre-existing,
unmodified daily-loss/consecutive-loss halt in `record_outcome()` below.
Keeping them separate matters: if the Martingale cycle length
(`martingale_level`) were allowed to reset the SAME counter the hard halt
watches, the halt could become unreachable whenever the cycle length is
shorter than the halt threshold (the counter would keep resetting to 0
before ever reaching the halt's threshold). The hard halt is still the
ultimate backstop regardless of where the Martingale cycle is.

Scaling stake after a loss does not change a strategy's expected value --
it only concentrates the same expected loss into a smaller number of
larger, more consequential events. That was true when this constraint was
first written and remains true now that it's configurable.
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
    martingale_streak: int = 0   # separate from consecutive_losses -- see module docstring
    open_trade_count_by_symbol: dict = field(default_factory=dict)
    cooldown_until: float | None = None  # unix epoch
    halted: bool = False
    halt_reason: str = ""


class RiskManager:
    def __init__(self, fixed_stake: float, max_daily_loss_fraction: float,
                 max_consecutive_losses: int, cooldown_seconds: float,
                 max_concurrent_trades_per_symbol: int, allow_martingale: bool = False,
                 martingale_factor: float = 1.0, martingale_level: int = 0):
        self.fixed_stake = fixed_stake
        self.max_daily_loss_fraction = max_daily_loss_fraction
        self.max_consecutive_losses = max_consecutive_losses
        self.cooldown_seconds = cooldown_seconds
        self.max_concurrent_trades_per_symbol = max_concurrent_trades_per_symbol
        self.allow_martingale = allow_martingale
        self.martingale_factor = martingale_factor
        self.martingale_level = martingale_level
        if allow_martingale and (martingale_factor <= 1.0 or martingale_level <= 0):
            raise ValueError(
                f"allow_martingale=True requires martingale_factor > 1.0 and "
                f"martingale_level > 0 (got factor={martingale_factor}, level={martingale_level}) "
                f"-- otherwise this silently behaves like fixed staking while claiming "
                f"to be Martingale, which is worse than either deliberately."
            )

    def next_stake(self, state: RiskState) -> float:
        """Fixed stake, unless Martingale staking is enabled: then stake
        scales by `martingale_factor` for every consecutive loss in the
        CURRENT cycle (state.martingale_streak), which record_outcome()
        resets to 0 on a win or after `martingale_level` losses without one.
        Disabled (allow_martingale=False) is still the only structurally
        safe mode -- this function returning self.fixed_stake unconditionally
        in that case is unchanged from before."""
        if not self.allow_martingale or self.martingale_level <= 0:
            return self.fixed_stake
        return self.fixed_stake * (self.martingale_factor ** state.martingale_streak)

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
        """Updates state after a trade settles. consecutive_losses drives
        can_trade()'s cooldown/halt check and is NEVER used to size the next
        stake. martingale_streak is the separate counter next_stake() DOES
        read when Martingale is enabled -- it resets on a win, or on
        reaching martingale_level without one (the cycle completes and
        restarts at base stake rather than continuing to scale)."""
        now = now if now is not None else time.time()
        state.current_balance += pnl
        state.trades_today += 1
        state.open_trade_count_by_symbol[symbol] = max(0, state.open_trade_count_by_symbol.get(symbol, 0) - 1)

        if won:
            state.consecutive_losses = 0
            state.cooldown_until = None
            state.martingale_streak = 0
        else:
            state.consecutive_losses += 1
            if state.consecutive_losses >= self.max_consecutive_losses:
                state.cooldown_until = now + self.cooldown_seconds
            if self.allow_martingale and self.martingale_level > 0:
                state.martingale_streak += 1
                if state.martingale_streak >= self.martingale_level:
                    state.martingale_streak = 0

        daily_loss_fraction = ((state.session_start_balance - state.current_balance)
                                / state.session_start_balance) if state.session_start_balance > 0 else 0.0
        if daily_loss_fraction >= self.max_daily_loss_fraction:
            state.halted = True
            state.halt_reason = f"Max daily loss reached ({daily_loss_fraction:.1%})"

        return state

    def register_open_trade(self, state: RiskState, symbol: str) -> RiskState:
        state.open_trade_count_by_symbol[symbol] = state.open_trade_count_by_symbol.get(symbol, 0) + 1
        return state
