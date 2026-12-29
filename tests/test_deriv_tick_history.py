"""Regression test for the 2026-12-29 get_tick_history fix: it used to
discard the `times` array from Deriv's ticks_history response, keeping only
`prices` -- which meant nothing could do wall-clock-accurate tick-interval
estimation (needed by monte_carlo/tick_level.py for its "seconds" duration
candidates). This confirms both parallel arrays now come back correctly,
and that malformed entries are skipped on both sides together (not just
one, which would silently misalign the two arrays)."""

from __future__ import annotations

import asyncio
import logging

import pytest

from execution.deriv_api import DerivClient


def _make_client() -> DerivClient:
    return DerivClient(app_id="test-app-id", api_token="test-token", logger=logging.getLogger("test"))


def test_get_tick_history_returns_parallel_prices_and_epochs():
    client = _make_client()

    async def fake_send(payload, timeout=None):
        assert payload["ticks_history"] == "R_100"
        assert payload["style"] == "ticks"
        return {"history": {"prices": [100.1, 100.2, 100.3], "times": [1000.0, 1002.0, 1004.0]}}

    client.send = fake_send
    prices, epochs = asyncio.run(client.get_tick_history("R_100", count=3))

    assert prices == pytest.approx([100.1, 100.2, 100.3])
    assert epochs == pytest.approx([1000.0, 1002.0, 1004.0])
    assert len(prices) == len(epochs)


def test_get_tick_history_skips_malformed_entries_on_both_sides():
    client = _make_client()

    async def fake_send(payload, timeout=None):
        return {"history": {"prices": [100.1, "bad", 100.3], "times": [1000.0, 1002.0, 1004.0]}}

    client.send = fake_send
    prices, epochs = asyncio.run(client.get_tick_history("R_100", count=3))

    # The malformed middle entry is dropped from BOTH arrays together, so
    # they stay aligned (price[i] really did occur at epoch[i]) rather than
    # one array silently shrinking out of step with the other.
    assert prices == pytest.approx([100.1, 100.3])
    assert epochs == pytest.approx([1000.0, 1004.0])


def test_get_tick_history_handles_empty_response():
    client = _make_client()

    async def fake_send(payload, timeout=None):
        return {"history": {}}

    client.send = fake_send
    prices, epochs = asyncio.run(client.get_tick_history("R_100", count=3))

    assert prices == []
    assert epochs == []
