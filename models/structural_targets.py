"""
Structural Target/Obstacle Model (spec section 25): before recommending a
long expiry, check whether there's a nearby resistance/support level the
price would have to clear first -- a directionally-correct thesis can still
be a bad trade if price is about to run into a wall. Built entirely from
features/structure.py's already-causal confirmed-swing levels; this module
does not touch future data at all, it just restates existing causal
quantities (distance to last swing high/low) in obstacle-distance terms,
scaled by ATR so "near" is relative to current volatility rather than an
absolute price distance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_structural_obstacles(feats: pd.DataFrame) -> pd.DataFrame:
    """Returns, for each row: distance (in ATR units) to the nearest
    confirmed resistance (swing high) above and support (swing low) below
    current price, plus a 0..1 obstacle_risk_call / obstacle_risk_put score
    (higher = a wall is close, i.e. riskier to recommend a longer expiry in
    that direction)."""
    # atr_pct_14 is already ATR expressed as a fraction of price, matching
    # the units dist_to_last_swing_{high,low} are in -- no need for raw
    # close here at all (build_all_features doesn't carry it through).
    atr_pct = feats.get("atr_pct_14", pd.Series(np.nan, index=feats.index)).replace(0, np.nan)

    dist_to_high = feats.get("dist_to_last_swing_high", pd.Series(np.nan, index=feats.index))
    dist_to_low = feats.get("dist_to_last_swing_low", pd.Series(np.nan, index=feats.index))

    # dist_to_last_swing_high = (close - swing_high) / close -- negative if
    # price is below that swing high (the normal "resistance above" case).
    obstacle_dist_call_atr = (-dist_to_high).abs() / atr_pct
    obstacle_dist_put_atr = dist_to_low.abs() / atr_pct

    # Closer obstacle (fewer ATRs away) => higher risk score. 3+ ATR away is
    # treated as "no meaningful obstacle" (risk -> 0).
    obstacle_risk_call = np.clip(1.0 - obstacle_dist_call_atr / 3.0, 0.0, 1.0)
    obstacle_risk_put = np.clip(1.0 - obstacle_dist_put_atr / 3.0, 0.0, 1.0)

    return pd.DataFrame({
        "obstacle_distance_call_atr": obstacle_dist_call_atr,
        "obstacle_distance_put_atr": obstacle_dist_put_atr,
        "obstacle_risk_call": obstacle_risk_call.fillna(0.0),
        "obstacle_risk_put": obstacle_risk_put.fillna(0.0),
    }, index=feats.index)
