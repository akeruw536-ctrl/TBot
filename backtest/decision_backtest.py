"""
Decision-level backtest (spec sections 26-27, 51): turns a walk-forward
report's raw out-of-sample probabilities into CALL/PUT/NO_TRADE decisions at
a confidence threshold, and asks the question this whole project exists to
answer -- not "what's the model's raw accuracy" (already reported by
backtest/walkforward.py) but "if the engine only acts when it's confident,
is accuracy on THOSE specific decisions actually better than doing nothing
or acting randomly."

Per spec section 51, this explicitly does NOT optimize for trade frequency:
a threshold that trades on 2% of rows at genuinely elevated accuracy is a
more useful result than one that trades on 80% of rows at the baseline rate,
even though the first produces far fewer "trades" to report. Both the trade
rate and the conditional accuracy are reported side by side for every
threshold, specifically so a result can't be dressed up by hiding one.

NO_TRADE is the default at every threshold where the model isn't confident
enough to commit to CALL or PUT -- this mirrors spec section 3/48's
"NO_TRADE is first-class," applied retrospectively over already-collected
out-of-sample predictions (this module makes no new predictions and fits no
models of its own).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ThresholdResult:
    threshold: float
    n_total: int
    n_traded: int
    trade_rate: float
    accuracy_on_traded: float          # fraction of traded decisions where CALL/PUT matched y_true
    accuracy_ci95_halfwidth: float      # normal-approximation 95% CI half-width on accuracy_on_traded
    baseline_accuracy_on_same_rows: float  # majority-class rate, restricted to the SAME rows this threshold traded


def evaluate_confidence_thresholds(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray,
                                    up_class=1, down_class=-1,
                                    thresholds: tuple[float, ...] = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)
                                    ) -> list[ThresholdResult]:
    """At each threshold: trade CALL if P(up) >= threshold, PUT if
    P(down) >= threshold, otherwise NO_TRADE. Reports accuracy ONLY on rows
    where a trade was actually taken -- exactly what would have happened had
    the engine followed its own confidence rule."""
    up_idx = int(np.where(classes == up_class)[0][0]) if up_class in classes else None
    down_idx = int(np.where(classes == down_class)[0][0]) if down_class in classes else None

    results = []
    overall_majority = classes[np.argmax([np.sum(y_true == c) for c in classes])]

    for thr in thresholds:
        call_mask = proba[:, up_idx] >= thr if up_idx is not None else np.zeros(len(y_true), dtype=bool)
        put_mask = proba[:, down_idx] >= thr if down_idx is not None else np.zeros(len(y_true), dtype=bool)
        # A row can't be both -- at high thresholds this basically never
        # happens, but guard it explicitly (treat as NO_TRADE, i.e. drop both).
        conflict = call_mask & put_mask
        call_mask &= ~conflict
        put_mask &= ~conflict
        traded_mask = call_mask | put_mask

        n_traded = int(traded_mask.sum())
        if n_traded == 0:
            results.append(ThresholdResult(thr, len(y_true), 0, 0.0, float("nan"), float("nan"), float("nan")))
            continue

        predicted = np.where(call_mask[traded_mask], up_class, down_class)
        correct = predicted == y_true[traded_mask]
        acc = float(correct.mean())
        # Normal-approximation 95% CI half-width -- a crude but honest way
        # to flag "this accuracy estimate is from too few trades to mean
        # anything," which matters a lot at high thresholds where n_traded
        # can get very small.
        ci_halfwidth = float(1.96 * np.sqrt(acc * (1 - acc) / n_traded)) if n_traded > 1 else float("nan")

        baseline_on_traded = float((y_true[traded_mask] == overall_majority).mean())

        results.append(ThresholdResult(
            threshold=thr, n_total=len(y_true), n_traded=n_traded,
            trade_rate=n_traded / len(y_true), accuracy_on_traded=acc,
            accuracy_ci95_halfwidth=ci_halfwidth,
            baseline_accuracy_on_same_rows=baseline_on_traded,
        ))
    return results


def print_threshold_results(horizon_name: str, results: list[ThresholdResult]) -> None:
    print(f"\n--- Decision backtest: {horizon_name} ---")
    print(f"  {'thr':>5} {'trade_rate':>11} {'n_traded':>9} {'acc_on_traded':>14} {'95% CI +/-':>11} {'baseline(same rows)':>20}")
    for r in results:
        if r.n_traded == 0:
            print(f"  {r.threshold:>5.2f} {'0.0%':>11} {0:>9} {'--':>14} {'--':>11} {'--':>20}")
            continue
        print(f"  {r.threshold:>5.2f} {r.trade_rate*100:>10.1f}% {r.n_traded:>9} "
              f"{r.accuracy_on_traded*100:>13.1f}% {r.accuracy_ci95_halfwidth*100:>10.1f}% "
              f"{r.baseline_accuracy_on_same_rows*100:>19.1f}%")
