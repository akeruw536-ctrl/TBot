"""
Model Registry (spec section 27, 39): persists full provenance for every
trained production model into data/schemas.py's `model_versions` table --
"never silently replace a production model." Deploying a new version
explicitly deactivates the previous one (`is_active=0`) in the SAME
transaction that activates the new one, rather than deleting or overwriting
its row -- the full history of every model ever deployed stays queryable.
"""

from __future__ import annotations

import json
import sqlite3
import time

from data.storage import save_model_version
from models.production_model import ProductionModel


def register_model(conn: sqlite3.Connection, pm: ProductionModel, symbol: str,
                    validation_metrics: dict | None = None, calibration_metrics: dict | None = None,
                    training_start_epoch: float = 0.0, training_end_epoch: float = 0.0,
                    activate: bool = True) -> None:
    if activate:
        conn.execute(
            "UPDATE model_versions SET is_active = 0 WHERE symbol = ? AND horizon_seconds = ?",
            (symbol, pm.horizon_bars),
        )
    save_model_version(
        conn, model_id=pm.version_tag, symbol=symbol, horizon_seconds=pm.horizon_bars,
        algorithm="hist_gradient_boosting", feature_version="v1",
        training_start_epoch=training_start_epoch, training_end_epoch=training_end_epoch,
        parameters_json=json.dumps({"feature_cols": pm.feature_cols, "trained_on_rows": pm.trained_on_rows}),
        train_metrics_json=None,
        validation_metrics_json=json.dumps(validation_metrics) if validation_metrics else None,
        test_metrics_json=None,
        calibration_metrics_json=json.dumps(calibration_metrics) if calibration_metrics else None,
        created_epoch=time.time(), is_active=1 if activate else 0,
    )
    conn.commit()


def get_active_model_id(conn: sqlite3.Connection, symbol: str, horizon_bars: int) -> str | None:
    row = conn.execute(
        "SELECT model_id FROM model_versions WHERE symbol = ? AND horizon_seconds = ? AND is_active = 1",
        (symbol, horizon_bars),
    ).fetchone()
    return row[0] if row else None
