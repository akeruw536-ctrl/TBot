"""Trend Evidence Engine (spec section 6B): EMA relationships/slopes/
separation, ADX/DI, and trend persistence, combined as one engine's own
internal consensus (how many of these genuinely-different trend measures
agree) rather than a flat average -- partial defense against the "stack
correlated indicators" trap even within a single evidence source."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe(feats: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    return feats[col].fillna(default) if col in feats.columns else pd.Series(default, index=feats.index)


EMA_SLOPE_COLS = ["ema_slope_5", "ema_slope_10", "ema_slope_20", "ema_slope_50"]
EMA_SEP_COLS = ["ema_sep_5_10", "ema_sep_10_20", "ema_sep_20_50"]
PERSISTENCE_COLS = ["trend_persistence_10", "trend_persistence_20", "trend_persistence_50"]


def compute_trend_evidence(feats: pd.DataFrame) -> pd.DataFrame:
    n = len(feats)
    slope_signs = np.array([np.sign(_safe(feats, c).to_numpy()) for c in EMA_SLOPE_COLS if c in feats.columns])
    sep_signs = np.array([np.sign(_safe(feats, c).to_numpy()) for c in EMA_SEP_COLS if c in feats.columns])
    di_diff = _safe(feats, "di_diff").to_numpy()
    adx = _safe(feats, "adx").to_numpy()

    all_signs = np.vstack([slope_signs, sep_signs, np.sign(di_diff).reshape(1, -1)]) if len(slope_signs) else \
        np.sign(di_diff).reshape(1, -1)
    mean_sign = all_signs.mean(axis=0)
    direction = np.sign(mean_sign)
    agreement = np.abs(mean_sign)  # fraction of measures agreeing with the majority direction, signed-mean style

    persistence_vals = [_safe(feats, c).to_numpy() for c in PERSISTENCE_COLS if c in feats.columns]
    persistence = np.mean(persistence_vals, axis=0) if persistence_vals else np.zeros(n)

    adx_strength = np.clip(adx / 50.0, 0.0, 1.0)  # ADX>50 treated as max trend strength
    confidence = np.clip(0.4 * agreement + 0.35 * adx_strength + 0.25 * np.clip(persistence, 0, 1), 0.0, 1.0)
    strength = adx_strength

    state = np.where(direction > 0, "TRENDING_UP", np.where(direction < 0, "TRENDING_DOWN", "NO_TREND"))
    state = np.where(adx < 15, "NO_TREND", state)  # low ADX overrides a noisy direction read

    return pd.DataFrame({"direction": direction, "confidence": confidence,
                          "strength": strength, "state": state}, index=feats.index)
