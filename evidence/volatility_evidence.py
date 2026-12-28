"""Volatility Evidence Engine (spec section 6D). Deliberately NON-directional
-- volatility doesn't have a CALL/PUT lean of its own, it has an opinion on
whether CURRENT conditions are suitable for the strategy at all. direction
is always 0 here; `suitability` (0..1) is what fusion actually uses, as a
multiplier on overall confidence, the same way regime compatibility works."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe(feats: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    return feats[col].fillna(default) if col in feats.columns else pd.Series(default, index=feats.index)


def compute_volatility_evidence(feats: pd.DataFrame) -> pd.DataFrame:
    vol_zscore = _safe(feats, "vol_zscore_20").to_numpy()
    compression = _safe(feats, "compression_candle", default=1.0).to_numpy()
    expansion = _safe(feats, "expansion_candle", default=1.0).to_numpy()
    vol_expansion_ratio = _safe(feats, "vol_expansion_ratio", default=1.0).to_numpy()

    # Both extremes are unsuitable: abnormally quiet (nothing to trade) and
    # abnormally volatile (noise swamps signal) both reduce suitability.
    # Suitability peaks at moderate, slightly-expanding volatility.
    distance_from_ideal = np.abs(vol_zscore - 0.3)
    suitability = np.clip(1.0 - distance_from_ideal / 2.5, 0.0, 1.0)
    suitability = np.where(vol_zscore > 2.5, suitability * 0.3, suitability)      # abnormal spike
    suitability = np.where(compression > 1.5, suitability * 0.6, suitability)     # too dead

    state = np.where(vol_zscore > 2.0, "HIGH_VOLATILITY",
                      np.where(vol_zscore < -1.0, "LOW_VOLATILITY",
                               np.where(compression > 1.3, "COMPRESSED",
                                        np.where(expansion > 1.3, "EXPANDING", "NORMAL_VOLATILITY"))))

    return pd.DataFrame({"direction": 0.0, "confidence": 0.0, "strength": np.abs(vol_zscore) / 3.0,
                          "state": state, "suitability": suitability}, index=feats.index)
