"""
Integration tests for Phase D additions: the single authoritative pipeline's
active-trade blocking, the model registry's versioning discipline, and the
LiveExecution safety gate. These complement (not replace) the look-ahead
suite in test_no_lookahead.py and the risk-manager unit tests in
test_risk_manager.py -- spec section 32's broader test list (data-layer,
MTF-alignment, Monte-Carlo-reproducibility, backtesting-leakage tests) is
still only partially covered; see the final report's "Known Limitations".
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from app.pipeline_backtest import run_pipeline_backtest
from data.storage import connect, init_db
from models.production_model import train_production_model
from models.registry import register_model, get_active_model_id
from execution.adapters import LiveExecution
from app.config import load_config


def test_active_trade_blocking_structurally_prevents_overlap(tmp_path):
    """Spec section 22's bug: a trade must stay 'active' until its duration
    expires, and must block new entries on the same symbol meanwhile. This
    asserts the blocked count is strictly positive on a run that produces
    at least one trade -- the bug this fixes made that count always zero."""
    summary = run_pipeline_backtest(symbol="R_10", timeframes=["1m"], base_timeframe="1m",
                                     n_ticks=40000, live_split_frac=0.6, seed=3)
    if summary.n_trades > 0:
        assert summary.n_blocked_by_active_trade > 0, (
            "A trade was opened but no subsequent bar was ever blocked by it -- "
            "the active-trade overlap bug may have regressed."
        )
    # Regardless of trade count, no decision should claim to be both an
    # active-trade-block AND a fresh trade in the same record.
    for d in summary.decisions:
        if d.reason_factors.get("active_trade_block"):
            assert d.direction == "NO_TRADE"


def test_model_registry_never_deletes_deactivated_versions(tmp_path):
    db_path = str(tmp_path / "registry.sqlite3")
    init_db(db_path)
    conn = connect(db_path)

    X = np.random.default_rng(0).normal(size=(300, 5))
    y = (X[:, 0] > 0).astype(float)
    cols = [f"f{i}" for i in range(5)]
    pm1 = train_production_model(X, y, cols, "h5", 5, random_state=0)
    register_model(conn, pm1, symbol="R_10")
    assert get_active_model_id(conn, "R_10", 5) == pm1.version_tag

    time.sleep(1.1)   # version tags are timestamp-derived; ensure distinctness
    pm2 = train_production_model(X, y, cols, "h5", 5, random_state=1)
    register_model(conn, pm2, symbol="R_10")

    rows = conn.execute("SELECT model_id, is_active FROM model_versions WHERE symbol='R_10'").fetchall()
    assert len(rows) == 2, "Deploying a new model version must not delete the old row (full provenance history)."
    assert get_active_model_id(conn, "R_10", 5) == pm2.version_tag
    inactive = [r for r in rows if r[0] == pm1.version_tag][0]
    assert inactive[1] == 0, "The superseded model must be marked inactive, not left (falsely) active."
    conn.close()


def test_live_execution_refuses_outside_live_mode():
    cfg = load_config("config.yaml")
    assert cfg.mode != "live"
    with pytest.raises(RuntimeError):
        LiveExecution(client=None, cfg=cfg)
