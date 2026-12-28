"""Unit tests for risk/risk_manager.py -- pure state-machine logic, fully
verifiable without any market data.

UPDATE: Martingale staking is no longer unconditionally rejected -- it was
enabled at the account owner's explicit instruction (factor 1.7, level 5).
`test_stake_never_changes_after_losses` below still verifies the ORIGINAL,
still-default (allow_martingale=False) behavior is completely unchanged.
The new `test_martingale_*` tests verify the opt-in scaling behavior itself:
cycle length, reset-on-win, and that a misconfigured enable (factor<=1 or
level<=0) still fails loudly rather than silently acting like fixed
staking."""

import pytest

from risk.risk_manager import RiskManager, RiskState


def test_rejects_incoherent_martingale_config():
    """allow_martingale=True with no real factor/level is rejected -- this
    used to mean "any Martingale at all," now it means "a Martingale flag
    that wouldn't actually do anything, which is worse than either
    deliberately enabled or deliberately absent.\""""
    with pytest.raises(ValueError):
        RiskManager(fixed_stake=10, max_daily_loss_fraction=0.05, max_consecutive_losses=4,
                    cooldown_seconds=300, max_concurrent_trades_per_symbol=1, allow_martingale=True)


def test_martingale_scales_and_cycles():
    rm = RiskManager(fixed_stake=1.0, max_daily_loss_fraction=0.99, max_consecutive_losses=50,
                      cooldown_seconds=0, max_concurrent_trades_per_symbol=1,
                      allow_martingale=True, martingale_factor=1.7, martingale_level=5)
    state = RiskState(session_start_balance=1000.0, current_balance=1000.0)
    stakes = []
    for _ in range(10):
        stakes.append(round(rm.next_stake(state), 3))
        rm.record_outcome(state, "R_10", won=False, pnl=-stakes[-1])
    expected_cycle = [1.0, 1.7, 2.89, 4.913, 8.352]
    assert stakes[:5] == expected_cycle
    assert stakes[5:10] == expected_cycle, "cycle must restart at base stake after martingale_level losses"


def test_martingale_resets_on_win():
    rm = RiskManager(fixed_stake=1.0, max_daily_loss_fraction=0.99, max_consecutive_losses=50,
                      cooldown_seconds=0, max_concurrent_trades_per_symbol=1,
                      allow_martingale=True, martingale_factor=1.7, martingale_level=5)
    state = RiskState(session_start_balance=1000.0, current_balance=1000.0)
    rm.record_outcome(state, "R_10", won=False, pnl=-1.0)
    rm.record_outcome(state, "R_10", won=False, pnl=-1.7)
    assert round(rm.next_stake(state), 3) == 2.89
    rm.record_outcome(state, "R_10", won=True, pnl=5.0)
    assert rm.next_stake(state) == 1.0, "a win must reset the streak immediately, mid-cycle"


def test_stake_never_changes_after_losses():
    rm = RiskManager(fixed_stake=10, max_daily_loss_fraction=0.5, max_consecutive_losses=10,
                      cooldown_seconds=60, max_concurrent_trades_per_symbol=1)
    state = RiskState(session_start_balance=1000, current_balance=1000)
    stakes = []
    for _ in range(5):
        stakes.append(rm.next_stake(state))
        state = rm.record_outcome(state, "R_10", won=False, pnl=-10)
    assert all(s == 10 for s in stakes), f"stake must stay fixed, got {stakes}"


def test_daily_loss_halt():
    rm = RiskManager(fixed_stake=10, max_daily_loss_fraction=0.05, max_consecutive_losses=10,
                      cooldown_seconds=60, max_concurrent_trades_per_symbol=1)
    state = RiskState(session_start_balance=100, current_balance=100)
    for _ in range(4):
        state = rm.record_outcome(state, "R_10", won=False, pnl=-10)
    allowed, reason = rm.can_trade(state, "R_10")
    assert not allowed and "daily loss" in reason.lower()


def test_cooldown_after_consecutive_losses():
    rm = RiskManager(fixed_stake=10, max_daily_loss_fraction=0.9, max_consecutive_losses=3,
                      cooldown_seconds=100, max_concurrent_trades_per_symbol=1)
    state = RiskState(session_start_balance=1000, current_balance=1000)
    for _ in range(3):
        state = rm.record_outcome(state, "R_10", won=False, pnl=-10, now=1000.0)
    allowed, reason = rm.can_trade(state, "R_10", now=1000.0)
    assert not allowed and "cooldown" in reason.lower()
    allowed, _ = rm.can_trade(state, "R_10", now=1000.0 + 101)
    assert allowed


def test_max_concurrent_trades():
    rm = RiskManager(fixed_stake=10, max_daily_loss_fraction=0.5, max_consecutive_losses=10,
                      cooldown_seconds=60, max_concurrent_trades_per_symbol=1)
    state = RiskState(session_start_balance=1000, current_balance=1000)
    state = rm.register_open_trade(state, "R_10")
    allowed, reason = rm.can_trade(state, "R_10")
    assert not allowed and "concurrent" in reason.lower()
    allowed, _ = rm.can_trade(state, "R_25")
    assert allowed
