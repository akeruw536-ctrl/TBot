"""Regression test for the 2026-12-29 incident: data/historical.py:
simulate_ticks() seeded its RNG with Python's built-in hash(symbol), which
has been randomized per-process (PYTHONHASHSEED) for str since Python 3.3 --
so "the same seed produces the same synthetic data" only ever held WITHIN
one interpreter process, not across separate launches (a new pytest
invocation, a new shell, a worker restart). This was found while chasing an
intermittently-failing test that a fixed seed should have made fully
deterministic (tests/test_pipeline_integration.py::
test_active_trade_blocking_structurally_prevents_overlap) -- bisection
showed PYTHONHASHSEED alone explained every run-to-run difference, with
trade counts for the IDENTICAL call ranging from 5 to 62 across five
different hash seeds.

Fixed by replacing hash(symbol) with zlib.crc32(symbol.encode()), a plain
checksum with no per-process randomization (see
data/historical.py:_stable_symbol_offset). This locks that fix in by
actually spawning separate subprocesses with different PYTHONHASHSEED
values -- a same-process test cannot exercise this bug at all, since the
hash seed is fixed for the lifetime of one process either way.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

_SCRIPT = (
    "from data.historical import simulate_ticks\n"
    "import json\n"
    "df = simulate_ticks('R_10', 500, seed=42)\n"
    "print(json.dumps(df['price'].round(8).tolist()))\n"
)


def _run_with_hashseed(hashseed: str) -> list[float]:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = hashseed
    result = subprocess.run([sys.executable, "-c", _SCRIPT], cwd=os.getcwd(),
                             capture_output=True, text=True, timeout=30, env=env)
    assert result.returncode == 0, f"subprocess failed (PYTHONHASHSEED={hashseed}): {result.stderr}"
    return json.loads(result.stdout)


def test_simulate_ticks_is_reproducible_across_separate_process_launches():
    """The actual bug: the SAME seed, run in genuinely separate Python
    processes with different PYTHONHASHSEED values, must produce the exact
    same synthetic tick series. Before the fix, this failed for almost any
    two hash seeds (hash("R_10") differs essentially every launch)."""
    prices_0 = _run_with_hashseed("0")
    prices_1 = _run_with_hashseed("1")
    prices_12345 = _run_with_hashseed("12345")

    assert prices_0 == prices_1 == prices_12345, (
        "simulate_ticks('R_10', 500, seed=42) produced different data across "
        "processes with different PYTHONHASHSEED -- the hash(symbol) "
        "reproducibility bug may have regressed."
    )


def test_different_symbols_still_get_different_synthetic_series():
    """The fix must not accidentally make every symbol produce identical
    data (e.g. by dropping the per-symbol offset entirely) -- different
    symbols should still diverge, just reproducibly so."""
    from data.historical import simulate_ticks
    r10 = simulate_ticks("R_10", 200, seed=42)["price"].to_numpy()
    r100 = simulate_ticks("R_100", 200, seed=42)["price"].to_numpy()
    assert not (r10 == r100).all()
