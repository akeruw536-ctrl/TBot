"""
Unit tests for app/live_runner.py's cross-symbol concurrency cap
(_select_winners): "we can have a max of 3 open trades, not just one --
basically the top 3" (account owner, 2026-12-28). Each symbol is still
capped at ONE open trade at a time by engine/pipeline.py's active-trade
block (unchanged, exercised in tests/test_pipeline_integration.py) -- this
is the separate, account-wide cap across DIFFERENT symbols.

These are pure unit tests against _select_winners() directly (no Deriv
client, no model training) so they run fast and test exactly the
arbitration/slot-accounting logic, independent of the rest of the pipeline.
"""

from __future__ import annotations

from app.live_runner import _select_winners, _SymbolRuntime
from engine.symbol_state import ActiveTrade
from risk.risk_manager import RiskState


def _make_runtimes(symbols):
    shared_risk_state = RiskState(session_start_balance=1000.0, current_balance=1000.0)
    return {sym: _SymbolRuntime(sym, "1m", shared_risk_state) for sym in symbols}


def _fake_candidate(prob_itm, consensus, symbol):
    # (prob_itm, consensus_strength, symbol, decision, settlement) -- only
    # the first three fields matter to _select_winners; decision/settlement
    # are opaque placeholders here.
    return (prob_itm, consensus, symbol, f"decision_for_{symbol}", None)


def test_top_three_of_five_execute_when_nothing_already_open():
    runtimes = _make_runtimes(["R_10", "R_25", "R_50", "R_75", "R_100"])
    candidates = sorted([
        _fake_candidate(0.90, 0.6, "R_10"),
        _fake_candidate(0.85, 0.6, "R_25"),
        _fake_candidate(0.80, 0.6, "R_50"),
        _fake_candidate(0.75, 0.6, "R_75"),
        _fake_candidate(0.70, 0.6, "R_100"),
    ], key=lambda c: (c[0], c[1]), reverse=True)

    winners, already_open = _select_winners(candidates, runtimes, max_concurrent_open_trades=3)

    assert already_open == 0
    assert [w[2] for w in winners] == ["R_10", "R_25", "R_50"], (
        "The three highest-probability candidates must win, in probability order."
    )


def test_budget_reduced_by_trades_already_open_on_other_symbols():
    runtimes = _make_runtimes(["R_10", "R_25", "R_50", "R_75", "R_100"])
    # R_75 and R_100 already have an open trade from a previous round and
    # therefore do NOT appear as candidates this round (engine/pipeline.py
    # would have returned NO_TRADE "already active" for them).
    runtimes["R_75"].state.active_trade = ActiveTrade(
        symbol="R_75", direction="CALL", entry_bar_index=0, expiry_bar_index=30,
        entry_epoch=0.0, expiry_epoch=1800.0, stake=1.0)
    runtimes["R_100"].state.active_trade = ActiveTrade(
        symbol="R_100", direction="PUT", entry_bar_index=0, expiry_bar_index=30,
        entry_epoch=0.0, expiry_epoch=1800.0, stake=1.0)

    candidates = sorted([
        _fake_candidate(0.90, 0.6, "R_10"),
        _fake_candidate(0.85, 0.6, "R_25"),
        _fake_candidate(0.80, 0.6, "R_50"),
    ], key=lambda c: (c[0], c[1]), reverse=True)

    winners, already_open = _select_winners(candidates, runtimes, max_concurrent_open_trades=3)

    assert already_open == 2, "R_75 and R_100's pre-existing active trades must count toward the cap."
    assert [w[2] for w in winners] == ["R_10"], (
        "Only 1 slot remains (cap 3 - 2 already open) -- just the single best candidate should win."
    )


def test_at_cap_already_no_new_candidate_executes():
    runtimes = _make_runtimes(["R_10", "R_25", "R_50", "R_75", "R_100"])
    for sym in ("R_25", "R_50", "R_75"):
        runtimes[sym].state.active_trade = ActiveTrade(
            symbol=sym, direction="CALL", entry_bar_index=0, expiry_bar_index=30,
            entry_epoch=0.0, expiry_epoch=1800.0, stake=1.0)

    candidates = [_fake_candidate(0.99, 0.9, "R_10")]   # only one symbol still free to trade
    winners, already_open = _select_winners(candidates, runtimes, max_concurrent_open_trades=3)

    assert already_open == 3
    assert winners == [], "At the concurrency cap, no new trade should execute even with a strong candidate."


def test_default_cap_is_three():
    import os
    import importlib
    import app.live_runner as live_runner_module
    # Re-import with a clean environment to check the documented default
    # (3, per the account owner's explicit request) when the env var isn't set.
    os.environ.pop("MAX_CONCURRENT_OPEN_TRADES", None)
    importlib.reload(live_runner_module)
    assert live_runner_module.MAX_CONCURRENT_OPEN_TRADES == 3
