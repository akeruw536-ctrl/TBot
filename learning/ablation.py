"""
Ablation / Attribution Analysis (spec sections 30-31).

Two distinct questions, kept as two distinct functions rather than one
conflated "component importance" number:

1. AGGREGATE ABLATION (`run_ablation_study`): across a whole backtest
   window, how often does removing evidence source X change the fused
   direction or flip a trade decision to/from NO_TRADE? This measures each
   component's marginal contribution empirically, using the exact same
   `fuse_multi_evidence` entrypoint the live pipeline uses -- not a
   separate "importance score" computed some other way that could silently
   diverge from what the engine actually does.

2. PER-TRADE COUNTERFACTUAL (`counterfactual_for_trade`): for ONE already-
   made decision, would it have been made without component X? This is
   what a decision-snapshot audit actually needs ("why did it trade," and
   "was any single component doing all the work").

Both re-run `fuse_multi_evidence` on the PRECOMPUTED `evidence_sources`
dict from `engine/pipeline.py`'s `PipelineArtifacts` with one source
dropped -- cheap (no feature/model recomputation), and guaranteed to use
the live fusion logic rather than a parallel approximation of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fusion.fusion import fuse_multi_evidence, CALL, PUT, NO_TRADE
from fusion.uncertainty import compute_ensemble_uncertainty


@dataclass
class AblationResult:
    dropped_component: str
    n_bars: int
    direction_flip_rate: float          # fraction of bars where fusion_direction changed
    trade_to_no_trade_rate: float       # fraction of FULL-MODEL trades that became NO_TRADE without this component
    no_trade_to_trade_rate: float       # fraction of FULL-MODEL no-trades that became a trade without this component
    mean_consensus_strength_delta: float


@dataclass
class AblationStudy:
    full_model_n_trades: int
    results: list[AblationResult] = field(default_factory=list)


def _refuse(evidence_sources: dict, drop: str | None, volatility_evidence: pd.DataFrame,
            regime_label: pd.Series, regime_confidence: pd.Series,
            correlation_window: int, min_agreement_fraction: float) -> pd.DataFrame:
    sources = {k: v for k, v in evidence_sources.items() if k != drop}
    fused = fuse_multi_evidence(sources, volatility_evidence, regime_label, regime_confidence,
                                 correlation_window=correlation_window, min_agreement_fraction=min_agreement_fraction)
    unc = compute_ensemble_uncertainty(sources, correlation_window=correlation_window)
    return fused.join(unc)


def run_ablation_study(evidence_sources: dict[str, pd.DataFrame], volatility_evidence: pd.DataFrame,
                        regime_label: pd.Series, regime_confidence: pd.Series,
                        correlation_window: int = 500, min_agreement_fraction: float = 0.4
                        ) -> AblationStudy:
    full = _refuse(evidence_sources, None, volatility_evidence, regime_label, regime_confidence,
                   correlation_window, min_agreement_fraction)
    full_is_trade = full["fusion_direction"] != NO_TRADE
    n_trades = int(full_is_trade.sum())

    results = []
    for component in evidence_sources:
        ablated = _refuse(evidence_sources, component, volatility_evidence, regime_label, regime_confidence,
                           correlation_window, min_agreement_fraction)
        ablated_is_trade = ablated["fusion_direction"] != NO_TRADE

        direction_flip = (full["fusion_direction"] != ablated["fusion_direction"]).mean()
        t2n = float((full_is_trade & ~ablated_is_trade).sum()) / max(n_trades, 1)
        n2t = float((~full_is_trade & ablated_is_trade).sum()) / max(int((~full_is_trade).sum()), 1)
        strength_delta = float((full["consensus_strength"] - ablated["consensus_strength"]).mean())

        results.append(AblationResult(
            dropped_component=component, n_bars=len(full), direction_flip_rate=float(direction_flip),
            trade_to_no_trade_rate=t2n, no_trade_to_trade_rate=n2t,
            mean_consensus_strength_delta=strength_delta,
        ))
    return AblationStudy(full_model_n_trades=n_trades, results=results)


def counterfactual_for_trade(evidence_sources_at_t: dict[str, dict], volatility_row: dict,
                              regime_label: str, regime_confidence: float,
                              correlation_window_sources: dict[str, pd.DataFrame],
                              correlation_window: int = 500) -> dict:
    """Per-trade counterfactual (spec section 31): for a single bar `t`
    (identified by the caller already having sliced `correlation_window_sources`
    -- a trailing window of evidence ending at t, needed because correlation
    weighting is itself trailing-window-dependent), report whether the
    decision's DIRECTION would change with each evidence source removed.
    Returns {component_name: {"direction_without": ..., "would_flip": bool}}.
    """
    full = fuse_multi_evidence(correlation_window_sources, pd.DataFrame([volatility_row]),
                                pd.Series([regime_label]), pd.Series([regime_confidence]),
                                correlation_window=correlation_window).iloc[-1]
    out = {}
    for component in correlation_window_sources:
        sources = {k: v for k, v in correlation_window_sources.items() if k != component}
        if not sources:
            continue
        ablated = fuse_multi_evidence(sources, pd.DataFrame([volatility_row]),
                                       pd.Series([regime_label]), pd.Series([regime_confidence]),
                                       correlation_window=correlation_window).iloc[-1]
        out[component] = {
            "direction_without": ablated["fusion_direction"],
            "would_flip": bool(ablated["fusion_direction"] != full["fusion_direction"]),
        }
    return out
