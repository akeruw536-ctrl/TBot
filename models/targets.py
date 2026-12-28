"""
Label construction (spec sections 12-13): what the ML engine is trained to
predict.

IMPORTANT ASYMMETRY vs. every other module in this project: a label is
SUPPOSED to use future data -- "did price go up over the next H bars" is,
by definition, a statement about the future relative to row t. That is not
a look-ahead bug. The discipline instead is: labels must NEVER be fed back
in as model INPUT features, and a label computed using bars (t, t+h] must
never be paired with training-set rows whose decision time falls inside
that same window without an embargo gap (handled in backtest/purged_cv.py,
not here). This module only computes labels; it is deliberately kept
separate from features/ so the two can never be accidentally concatenated
into one "feature" matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DIRECTION_UP, DIRECTION_DOWN, DIRECTION_NEUTRAL = 1, -1, 0


def build_labels(candles: pd.DataFrame, horizons_bars: dict[str, int],
                  deadzone_frac: float = 0.0) -> pd.DataFrame:
    """For each named horizon (e.g. {"h5": 5, "h20": 20} bars), computes:
      future_return_<name>  = (close[t+h] - close[t]) / close[t]
      direction_<name>      = +1 / -1 / 0 (UP/DOWN/NEUTRAL), 0 only if
                               deadzone_frac > 0 and |return| is inside it
    Rows within h bars of the end of the series get NaN labels (there is no
    t+h yet) -- these rows are simply unusable for training/evaluation, not
    an error.
    """
    close = candles["close"]
    out = pd.DataFrame(index=candles.index)
    out["epoch"] = candles["epoch"] if "epoch" in candles.columns else np.arange(len(candles))

    for name, h in horizons_bars.items():
        future_close = close.shift(-h)
        ret = (future_close - close) / close
        out[f"future_return_{name}"] = ret
        if deadzone_frac > 0:
            direction = np.where(ret > deadzone_frac, DIRECTION_UP,
                                  np.where(ret < -deadzone_frac, DIRECTION_DOWN, DIRECTION_NEUTRAL))
        else:
            direction = np.where(ret > 0, DIRECTION_UP,
                                  np.where(ret < 0, DIRECTION_DOWN, DIRECTION_NEUTRAL))
        # Rows with no known future (shift produced NaN) must stay unlabeled,
        # not silently default to NEUTRAL.
        direction = pd.Series(direction, index=candles.index).where(ret.notna())
        out[f"direction_{name}"] = direction

    return out
