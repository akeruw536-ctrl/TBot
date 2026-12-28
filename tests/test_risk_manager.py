"""Unit tests for risk/risk_manager.py -- pure state-machine logic, fully
verifiable without any market data. The single most important property
tested here: next_stake() can never increase after a loss, because the spec
treats Martingale as a non-negotiable prohibition, not a tunable default."""

import pytest

from risk.risk_manager import RiskManager, RiskState


def test_rejects_martingale_at_construction():
    with pytest.raises(ValueError):
        RiskManager(fixed_stake=10, max_daily_loss_fraction=0.05, max_consecutive_losses=4,
                    cooldown_seconds=300, max_concurrent_trades_per_symbol=1, allow_martingale=True)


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
