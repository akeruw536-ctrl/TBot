# Audit → Repair → Integrate → Strengthen → Validate — Final Report

This report covers the work done against the Phase D specification: auditing
the existing Directional Market Intelligence Engine, repairing the
architectural flaw it found (components computed but never consulted by any
real decision path), and upgrading subsystem-by-subsystem per the spec's 47
sections. It does **not** cover Phase C (the engine's original build) except
where Phase D modified it.

## 1. What the audit found (Step 1)

Tracing the actual runtime path in the pre-Phase-D repo showed the real
decision flow was `app/backtest_runner.py` calling `fusion/fusion.py`'s
*two-source* `fuse_signals()` directly on ML + statistical-analogue output,
with regime, structure, trend, momentum, price-action, volatility, and
multi-timeframe features computed and stored but **never read by the
decision path** — "unused infrastructure," exactly what the spec's Step 1
asked to find. A second, structural bug: trades were registered and
immediately settled within the same loop iteration, so
`max_concurrent_trades_per_symbol` never actually blocked anything across
bars — a backtest that looked like it respected concurrency limits but
didn't.

## 2. The repair: one authoritative pipeline

`engine/pipeline.py` is now the single place a decision gets made.
`build_pipeline_artifacts()` precomputes everything vectorized once;
`step()` walks bar-by-bar, and is the only function that calls
`decide_trade()`. `app/backtest_runner.py` (the old entrypoint) is left in
place, unmodified, per the "do not remove existing capabilities" directive,
but `app/pipeline_backtest.py` is the one used for all new backtesting.

`engine/symbol_state.py`'s `ActiveTrade` + `step()`'s bar-0 check
(settle-if-expired, then block-if-still-open) is the fix for the
overlap bug. `execution_delay_bars` separates signal time from execution
time per spec section 23.

## 3. Modified files

| File | Change |
|---|---|
| `fusion/fusion.py` | Added `fuse_multi_evidence()` (multi-source, correlation-weighted). Old `fuse_signals()` kept unchanged for backward compatibility. |
| `app/config.py` | Added `DecisionConfig.max_uncertainty_normalized`. |
| `decision/trade_decision.py` | Added uncertainty gate (Gate 1b) and `extra_snapshot` passthrough into `reason_factors`. |
| `tests/test_no_lookahead.py` | Added `test_pattern_calibration_no_lookahead`. |
| `dashboard/terminal_dashboard.py` | Added `render_symbol_intelligence()` (per-symbol structured view); old `render_dashboard()` unchanged. |
| `monitoring/json_logger.py` | Added `format_decision_block()` (human-readable `[STATE]/[EVIDENCE]/[FUSION]/[ENTRY]/[MONTE_CARLO]/[DECISION]` rendering of the same JSON already logged). |

## 4. New files

**Evidence layer** (spec section 6): `evidence/base.py`, `structure_evidence.py`,
`trend_evidence.py`, `momentum_evidence.py`, `volatility_evidence.py`,
`price_action_evidence.py`, `correlation.py`, `ml_evidence.py`,
`analogue_evidence.py`, `models/pattern_calibration.py`. Every evidence
engine returns a standardized `{direction, confidence, strength, state}`
row; `correlation.py` computes trailing causal correlation between sources
to down-weight redundant ones, directly implementing "track correlation,
don't just stack indicators."

**Fusion & uncertainty** (sections 11-13): `fusion/uncertainty.py` — Shannon
entropy over weighted {CALL, PUT, NO_OPINION} mass, a field kept separate
from `consensus_strength` so "models disagree" and "models agree but
weakly" are distinguishable.

**Calibration** (section 7-8): `models/calibration.py` — isotonic
calibration wrapping raw classifier output. **Built but not wired into the
live pipeline** — see Known Limitations.

**Conditional Monte Carlo** (sections 16-19): `monte_carlo/conditional.py` —
regime-conditioned block bootstrap with structural barriers (target/
invalidation hit probabilities, time-to-target), falling back to
unconditional sampling when a regime has too little matched history
(flagged explicitly via `conditioning` field, never silently).

**Pipeline** (sections 2-5): `engine/__init__.py`, `engine/symbol_state.py`,
`engine/pipeline.py`.

**Backtester repair** (section 21-23): `app/pipeline_backtest.py` — genuine
walk-forward train/live split, active-trade-aware settlement loop,
execution delay, `ReproducibilityMetadata`.

**Execution & registry** (sections 27, 33, 39): `execution/adapters.py`
(`ExecutionAdapter`/`PaperExecution`/`DemoExecution`/`LiveExecution`,
one shared interface), `models/registry.py` (persists every trained model's
full provenance into the existing `model_versions` table; deploying a new
version deactivates, never deletes, the old one).

**Drift & attribution** (sections 29-31): `learning/feature_drift.py`
(PSI + KS + missingness + regime-frequency drift — explicitly separate
from `learning/online_learning.py`'s trade-outcome drift monitor),
`learning/ablation.py` (aggregate ablation study + per-trade counterfactual,
both reusing the live `fuse_multi_evidence` entrypoint rather than a
parallel approximation of it).

**Tests**: `tests/test_pipeline_integration.py` — active-trade blocking,
model-registry versioning discipline, `LiveExecution`'s mode gate.

## 5. Architecture (data → decision)

```
Raw ticks ─▶ candles (per timeframe) ─▶ features/* (per timeframe)
    │                                        │
    │                          features/multi_timeframe.py (merge, __{tf} suffix)
    │                                        │
    │                          regime/classifier.py, models/statistical.py,
    │                          fusion/anomaly.py, models/structural_targets.py
    │                                        │
    └──────────────▶  evidence/* (structure, trend, momentum, price_action,
                       + per-higher-timeframe trend/structure, ml, analogue)
                                        │
                       evidence/correlation.py (independence weights)
                                        │
                       fusion/fusion.py:fuse_multi_evidence
                                        │
                       fusion/uncertainty.py (ensemble entropy)
                                        │
                       fusion/entry_quality.py, fusion/anomaly.py (at t)
                                        │
                   monte_carlo/conditional.py (regime-conditioned, only if
                   fusion proposes a direction) ─▶ monte_carlo/expiry_selector.py
                                        │
                       decision/trade_decision.py:decide_trade
                       (consensus gate, uncertainty gate, anomaly gate,
                        entry-quality gate, obstacle gate, risk gate)
                                        │
                    engine/symbol_state.py (active-trade tracking)
                                        │
            execution/adapters.py (Paper/Demo/Live, same interface)
                                        │
          risk/risk_manager.py (settlement, daily-loss/consecutive-loss halts)
                                        │
        monitoring/json_logger.py + dashboard/terminal_dashboard.py
```

## 6. Test results

```
$ python3 -m pytest tests/ -q
.................
17 passed in 64.35s
```

9 look-ahead-bias regression tests (truncation tests across every
historically-conditioned module, pattern calibration included), 5
risk-manager unit tests, 3 new Phase D integration tests (active-trade
blocking, model-registry versioning, live-execution gating).

## 7. Backtest methodology

`app/pipeline_backtest.py:run_pipeline_backtest()`: candles collected via
`simulate_ticks` (live Deriv API still blocked by sandbox network policy —
see Known Limitations), hard chronological train/live split
(`live_split_frac`), production model trained ONLY on the training window,
`build_pipeline_artifacts()` run once over the full series (all
historically-conditioned sub-components internally expanding-window-refit,
never using future data at any given `t`), then `step()` walked bar-by-bar
over the live window only. Every settled trade's win/loss comes from
`step()`'s own settlement dict (`{"won": bool, "pnl": float}`), not from
inverting a balance total — this was a real bug caught and fixed during
Phase D (see `app/pipeline_backtest.py`'s module history).

Example run (`R_10`, 1m+5m timeframes, 50k simulated ticks, 60/40
train/live split): 4 trades, 16 bars correctly blocked by an active trade,
conditional Monte Carlo falling back to `unconditional_fallback` in
low-regime-sample conditions as designed (never silently treated as
`regime_matched`).

## 8. Exact commands

```bash
# Full test suite
python3 -m pytest tests/ -q

# A pipeline backtest (research mode, simulated ticks)
python3 -c "
from app.pipeline_backtest import run_pipeline_backtest
s = run_pipeline_backtest(symbol='R_10', timeframes=['1m','5m'], n_ticks=300000,
                           live_split_frac=0.7, seed=0, registry_db_path='runs/registry.sqlite3')
print(s.n_trades, s.n_blocked_by_active_trade, s.win_rate, s.final_balance)
"

# Ablation study on a built pipeline's artifacts
python3 -c "
from learning.ablation import run_ablation_study
# ... build `artifacts` via engine.pipeline.build_pipeline_artifacts first, then:
study = run_ablation_study(artifacts.evidence_sources, volatility_df,
                            artifacts.regimes['regime_label'], artifacts.regimes['regime_confidence'])
for r in study.results: print(r)
"

# Feature drift between a reference and current window
python3 -c "
from learning.feature_drift import compute_feature_drift
report = compute_feature_drift(reference_feats, current_feats)
print(report.drifted_features)
"
```

Demo/live modes are **not exercised** here — `execution/adapters.py`'s
`DemoExecution`/`LiveExecution` are implemented against Deriv's documented
API shape and this project's hardened `DerivClient`, but the sandbox
network policy blocks `api.derivws.com`, so they have never been run
against a live socket.

## 9. Known limitations

- **Live data is still blocked.** Every number in this report (and every
  prior phase's) comes from `simulate_ticks`, not real Deriv ticks. This is
  an environment constraint, not a design choice, and has never changed
  across phases.
- **Calibration layer built but not wired.** `models/calibration.py`'s
  `CalibratedModel`/isotonic calibration works standalone but
  `engine/pipeline.py:build_pipeline_artifacts` still calls
  `production_model.predict_proba_row` directly — raw HGB scores are used
  as the ML evidence source's confidence, not calibrated probabilities.
  This is the one explicit item from spec section 7-8 left disconnected.
- **Statistical analogue engine not yet widened to section 6F's full
  spec.** `models/statistical.py` returns `analogue_mean_outcome`/
  `analogue_agreement`/`analogue_count` — section 6F now also asks for
  `sample_size`/`similarity_quality`/`P(CALL)`/`P(PUT)`/`P(NEUTRAL)`/
  `MAE`/`MFE`/`time_to_move_distribution`, filtered jointly by symbol,
  regime, volatility, structural state, and horizon. Not done.
- **No regime × model × symbol × duration performance matrix** (spec
  section 10). Not started.
- **Feature-drift thresholds need a real reference window, not adjacent
  time splits.** The smoke test compared two halves of the same live
  window and flagged ~65% of features as "drifted" — PSI/KS on
  time-adjacent splits of autocorrelated market data will often cross
  threshold even with no real regime change. The module is correct; using
  it meaningfully requires comparing against the TRAINING window as the
  fixed reference, not an arbitrary later split.
- **Test coverage is partial relative to spec section 32's full list.**
  Covered: look-ahead bias (9 tests), risk manager (5), active-trade
  blocking / model registry / live-execution gating (3, new this phase).
  Not covered: data-layer tests (missing/duplicate ticks), MTF causal-
  alignment tests beyond the one existing merge test, Monte Carlo
  reproducibility-with-seed tests, fusion missing-model/conflicting-signal
  edge cases.
- **Per-trade counterfactual (`learning/ablation.py:counterfactual_for_trade`)
  is a post-hoc audit tool, not wired into the live decision loop or the
  immutable snapshot automatically** — it must be called explicitly against
  a flagged decision.
- **No statistically significant trading edge has been established or
  claimed at any point in this project**, across Deriv synthetic indices,
  Pocket Option binary options, or this directional engine. This report
  describes an audited, structurally-repaired, substantially more rigorous
  decision pipeline — not a validated source of profitable signals.

## 10. Research risks carried forward

- Simulated tick data may not reflect the true autocorrelation/regime
  structure of Deriv's actual synthetic index generator, so any backtest
  result (trade count, win rate) on `simulate_ticks` output may not
  transfer to real data even directionally.
- Regime-conditioned Monte Carlo can have small effective sample sizes for
  rare regimes, producing noisier single-horizon probability estimates
  (observed: one trade's duration selection had only 1 candidate in its
  robust plateau at `prob_itm≈0.833` — not necessarily wrong, but a smaller
  evidentiary base than a wider plateau would give).
- The system has selectivity built in by design (uncertainty gate,
  consensus gate, agreement-fraction cap) but trade frequency on simulated
  data has not been benchmarked against what would be "too selective to
  ever generate a usable live sample size" versus "appropriately
  selective" — that judgment needs real data and more wall-clock history
  than this environment can provide.

**This implementation is not claimed to be live-ready.** Live data access
remains blocked, the calibration layer is disconnected, the performance
matrix and full section-32 test suite are incomplete, and no edge has been
validated — per spec section 47's explicit instruction, none of that is
glossed over here.
