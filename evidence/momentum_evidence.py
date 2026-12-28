"""Momentum Evidence Engine (spec section 6C). Per the spec's explicit
warning, this does NOT just stack ROC/MACD/stochastic/RSI-slope and call
agreement "five confirmations" -- confidence is scaled by how many of these
genuinely distinct momentum measures actually agree (internal consensus),
and a detected divergence or deceleration explicitly CUTS confidence rather
than being ignored."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe(feats: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    return feats[col].fillna(default) if col in feats.columns else pd.Series(default, index=feats.index)


MOMENTUM_SIGN_COLS = ["roc_5", "roc_10", "macd_hist_12_26", "momentum_accel_5"]


def compute_momentum_evidence(feats: pd.DataFrame) -> pd.DataFrame:
    rsi = _safe(feats, "rsi_20", default=50.0).to_numpy()
    stoch_k = _safe(feats, "stoch_k_14", default=50.0).to_numpy()
    divergence = _safe(feats, "momentum_divergence").to_numpy()

    sign_measures = [np.sign(_safe(feats, c).to_numpy()) for c in MOMENTUM_SIGN_COLS if c in feats.columns]
    sign_measures.append(np.sign(rsi - 50.0))
    sign_measures.append(np.sign(stoch_k - 50.0))
    stacked = np.vstack(sign_measures)
    mean_sign = stacked.mean(axis=0)
    direction = np.sign(mean_sign)
    agreement = np.abs(mean_sign)  # internal consensus fraction, not a naive indicator count

    # Divergence (price/momentum sign mismatch) or deceleration directly
    # discounts confidence -- this is the "exhaustion" signal, not ignored.
    accel = _safe(feats, "momentum_accel_5").to_numpy()
    decelerating_against = np.where(direction > 0, np.clip(-accel, 0, None), np.clip(accel, 0, None))
    decel_penalty = np.clip(np.abs(decelerating_against) * 5.0, 0, 0.4)
    divergence_penalty = np.clip(np.abs(divergence) * 0.3, 0, 0.3)

    confidence = np.clip(agreement - decel_penalty - divergence_penalty, 0.0, 1.0)
    strength = np.clip(np.abs(rsi - 50.0) / 50.0, 0.0, 1.0)

    state = np.where(direction > 0, "BULLISH_MOMENTUM", np.where(direction < 0, "BEARISH_MOMENTUM", "FLAT_MOMENTUM"))
    state = np.where(decel_penalty > 0.2, "MOMENTUM_EXHAUSTING", state)

    return pd.DataFrame({"direction": direction, "confidence": confidence,
                          "strength": strength, "state": state}, index=feats.index)
