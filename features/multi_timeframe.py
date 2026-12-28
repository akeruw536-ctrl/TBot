"""
Multi-timeframe engine (spec section 9): merges feature tables from several
timeframes onto one base timeframe, respecting causality.

CAUSALITY NOTE: candles are built with resample(..., label="right",
closed="right") (see data/historical.py:build_candles), so a candle's
"epoch" is its CLOSE time -- the moment the bar, and therefore every feature
computed from it, actually becomes known. merge_asof(direction="backward")
against that epoch is therefore safe: a base-timeframe row at time T is
matched to the most recent higher-timeframe row whose close time is <= T,
i.e. a bar that has already fully closed by T. It can never see a
higher-timeframe bar that is still "in progress" at T.
"""

from __future__ import annotations

import pandas as pd

from features.technical import build_all_features


def build_multi_timeframe_features(
    candles_by_tf: dict[str, pd.DataFrame], base_timeframe: str,
) -> pd.DataFrame:
    """candles_by_tf: {timeframe: candle_df}, as returned by
    data.collector.collect_symbol. Returns one feature table indexed to
    base_timeframe's epochs, with every other timeframe's features merged in
    (column-suffixed by timeframe) via a causally-safe as-of join."""
    if base_timeframe not in candles_by_tf:
        raise ValueError(f"base_timeframe {base_timeframe!r} not in provided candles: "
                          f"{list(candles_by_tf)}")

    base_feats = build_all_features(candles_by_tf[base_timeframe]).sort_values("epoch")
    merged = base_feats

    for tf, candles in candles_by_tf.items():
        if tf == base_timeframe:
            continue
        tf_feats = build_all_features(candles).sort_values("epoch")
        tf_feats = tf_feats.rename(columns={c: f"{c}__{tf}" for c in tf_feats.columns if c != "epoch"})
        merged = pd.merge_asof(
            merged, tf_feats, on="epoch", direction="backward",
            allow_exact_matches=True,
        )

    return merged.reset_index(drop=True)


def hierarchical_alignment_summary(row: pd.Series, timeframes_bull_bear_cols: dict[str, str]) -> dict:
    """Example helper matching spec section 9's "4H bullish / 1H bullish /
    15M bullish / 5M bullish / 1M bearish" illustration: given a mapping of
    {timeframe: trend-direction column name} (e.g. structure_state or
    di_diff per timeframe), returns the per-timeframe sign for one row, so a
    downstream model/rule can see the alignment pattern rather than only a
    flattened vote. This is deliberately NOT turned into an automatic
    "majority vote = direction" rule here -- spec section 9 explicitly
    forbids that; the ML/statistical engines consume these as features and
    let the fusion layer (signal/fusion.py) decide what a given alignment
    pattern has actually meant historically.
    """
    return {tf: float(row[col]) if col in row and pd.notna(row[col]) else None
            for tf, col in timeframes_bull_bear_cols.items()}
