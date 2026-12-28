# Deriv Directional Market Intelligence Engine

A statistics-and-ML-first engine for Deriv synthetic indices (`R_10`,
`R_25`, `R_50`, `R_75`, `R_100`): given everything observable right now, is
price more likely to move up or down, how confident should that be, and
which expiry best matches the thesis. CALL / PUT / NO_TRADE are the only
three outputs, and **NO_TRADE is first-class** -- the engine is built to
say "I don't know" far more often than it trades.

## Honest status (read this first)

Everything in this repo has been exercised and tested against **simulated**
tick data (`data/historical.py:simulate_ticks`, a fixed-volatility random
walk), never against real market data. This sandbox's network policy
currently blocks `api.derivws.com`, so no component here has been validated
against actual Deriv price action yet. The simulated-data runs are useful
for exactly one thing: proving the pipeline **doesn't fabricate edge where
none exists** -- on pure random-walk data, every layer (ML accuracy,
decision-threshold accuracy, Monte Carlo expiry probabilities) correctly
lands at chance level. That is a pipeline-correctness result, not a
"this makes money" result. See `tests/test_no_lookahead.py` for the
look-ahead-bias regression suite and `app/backtest_runner.py` for the full
paper-mode simulation.

**To run against real data:** either allow `api.derivws.com` in Claude's
Settings → Capabilities (or your org admin's Capabilities page), or collect
data locally (`data/historical.py` needs no API token for market data --
it's a public endpoint) and feed it to `app/backtest_runner.py` via the
`candles=` argument.

## Architecture

```
data/            Tick fetching (public, no auth) + candle construction + SQLite storage
features/        Structure, trend, momentum, volatility, pattern, multi-timeframe features
regime/          Heuristic probabilistic regime classifier (TREND_UP/DOWN, RANGE, BREAKOUT, ...)
models/          Statistical analogue engine (causal k-NN), ML engine, production model, structural targets
backtest/        Purged walk-forward CV, honest metrics, decision-threshold backtest
fusion/          Signal fusion (ML + analogues + regime, correlation-aware), entry quality, anomaly detector
monte_carlo/     Block-bootstrap path simulation + robust expiry selection (NOT for direction, only expiry)
decision/        Trade Decision Engine (the fail-safe gate cascade) + Trade object
risk/            Risk manager -- fixed stake only, hard-blocks Martingale at two layers
execution/       Deriv WebSocket connection + order execution (ported from a prior project's hardened client)
learning/        Drift detection + retrain scheduling (rolling windows, never one-loss reactions)
monitoring/      Structured JSONL decision logging + live calibration tracking
dashboard/       Plain-text terminal dashboard
app/             Config loader (with hard safety rails) + the paper-mode backtest orchestrator
tests/           Look-ahead-bias regression suite + risk manager unit tests
```

## The decision pipeline, end to end

```
ticks -> candles -> features -> regime classification ----\
                              -> statistical analogues ----+--> fusion --> entry quality --> anomaly check
                              -> ML model probabilities ---/                                        |
                                                                                                      v
                                                                        structural obstacles --> Monte Carlo
                                                                        expiry selection --> risk manager --> Trade/NO_TRADE
```

Every gate in `decision/trade_decision.py` can independently force
NO_TRADE: weak fusion consensus, high anomaly score, ML/analogue
disagreement, poor entry quality, a nearby structural obstacle, no robust
expiry region, or a risk-manager block (daily loss limit, cooldown,
concurrency cap). None of these can be overridden by a strong signal
elsewhere -- that's the fail-safe principle this whole design is built
around.

## Why NO_TRADE dominates (and should)

A paper-mode run on 1,062 simulated "live" bars produced 84 trades (7.9%)
and 978 NO_TRADE decisions (92.1%). Among the 84 trades, win rate was 54.8%
-- statistically indistinguishable from 50% at that sample size, and below
the ~55.6% breakeven rate an 80%-payout binary option requires. That is the
**correct** behavior for a leak-free pipeline fed pure noise: it should
rarely trade, and when it does, it shouldn't show fake edge. The real test
-- whether any of this says something true about actual R_ price action --
is still pending real data.

## Safety rails (verified, not just documented)

- `app/config.py`'s `EngineConfig.__post_init__` refuses to load if
  `mode` isn't one of `research/paper/demo/live`, and refuses outright if
  `risk.allow_martingale: true` is set anywhere.
- `risk/risk_manager.py`'s `RiskManager.__init__` independently refuses
  `allow_martingale=True`, and `next_stake()` takes no loss-history
  argument at all -- there is no code path for it to scale from, not just a
  choice not to.
- `app/config.py:require_live_opt_in()` raises unless `mode == "live"`
  explicitly; nothing defaults to live.
- `tests/test_no_lookahead.py` mechanically verifies (by truncating input
  data and checking shared rows are bit-identical) that every
  temporally-sensitive module -- features, regime classifier, statistical
  analogue engine, anomaly detector -- cannot see its own future.
- `tests/test_risk_manager.py` verifies stake never changes after losses,
  daily-loss halting, cooldown timing, and concurrency limits.

## Running things

```bash
pip install -r requirements.txt --break-system-packages

# Look-ahead-bias regression suite + risk manager unit tests
pytest tests/ -v

# Full paper-mode backtest on simulated data (sanity check; see note above)
python3 -c "
from app.backtest_runner import run_paper_backtest
s = run_paper_backtest(n_ticks=300000, live_split_frac=0.7)
print(s.n_trades, s.win_rate, s.simulated_pnl)
"
```

## What's not yet built

- An incremental/streaming wrapper for the statistical analogue and anomaly
  engines (they currently operate on a full historical DataFrame per call;
  `app/live_runner.py` works around this by rebuilding the pipeline over a
  bounded rolling window on each new candle close, rather than a true
  tick-by-tick incremental update -- correct, but more compute per cycle
  than a stateful wrapper would need).
- Deep learning models (spec explicitly deprioritizes these until a simpler
  model is shown to beat chance out-of-sample, which hasn't happened yet).

## Deploying (Railway or any Docker host)

`app/live_runner.py` is the long-running worker. `Dockerfile` / `Procfile` /
`railway.json` are all set up for a one-command Railway deploy
(`railway up`, or connect the repo and let Railway build the Dockerfile).

**Before deploying:**

1. **Use Postgres (`DATABASE_URL` + `DB_SCHEMA`), not a mounted volume, for
   storage on Railway.** `data/storage.py:connect_configured()` uses
   Postgres automatically when `DATABASE_URL` is set (e.g. a Supabase
   database attached in Railway), namespaced under `DB_SCHEMA` (default
   `public`). This is what lets the model registry, decision history, and
   in-flight risk/trade state (open trade per symbol, daily-loss counter,
   Martingale streak) survive a redeploy or restart -- without it, Railway's
   container filesystem is wiped on every deploy and the bot starts
   completely blank each time, including forgetting it had a trade open. If
   `DATABASE_URL` isn't set, storage falls back to SQLite at `DB_PATH`,
   which still needs a mounted volume at `/app/data` to survive a restart.
2. **Set environment variables** from `.env.example` in Railway's dashboard
   (never commit a real `.env`). At minimum: `DERIV_API_TOKEN`.
3. **Set `numReplicas: 1`** (already set in `railway.json`) -- this is a
   stateful trading process; running two copies means two independent sets
   of decisions and, in live mode, double-submitted orders.
4. **Live orders require two independent, deliberate switches**:
   `config.yaml`'s `mode: live` AND the environment variable
   `LIVE_TRADING_CONFIRMED=yes`. Neither alone is enough. Leaving either
   unset runs in paper mode (decisions are made and logged, no orders are
   placed).

**The live Deriv network path (`execution/deriv_api.py`'s `DerivClient`,
used for both market data and order placement in demo/live mode) has never
been exercised against a real socket before this deploy** -- the
development sandbox this project was built in blocks outbound connections
to `api.derivws.com`. Railway is the first environment where this code can
even reach Deriv at all. That means the very first deploy run is
simultaneously: (a) the first real test of the authentication flow,
reconnect logic, and order-placement/ambiguous-buy-reconciliation paths,
and (b) if `LIVE_TRADING_CONFIRMED=yes`, real money placed through code
whose live-network behavior has no track record. Those are two separate
risks (software defects vs. no demonstrated trading edge) and both are
live simultaneously on a first `mode: live` deploy -- this is stated
plainly here, not to block the decision (that's the account owner's call),
but so it isn't a silent gap.

No statistically significant trading edge has been established at any
point in this project, across three independent attempts (Deriv synthetic
indices, Pocket Option binary options, and this directional engine). The
engine's gates (consensus threshold, uncertainty threshold, entry quality,
anomaly, regime compatibility) are designed to make it trade rarely and
abstain by default -- they are not a substitute for a validated edge, and
none of this report claims one exists.

**Live-deployment bug found and fixed (2026-12-28):** the first real
Railway deploy placed two real trades that won on Deriv's side but never
showed as settled in this engine's own bookkeeping, because trade
settlement was checked by local array position (`t >= expiry_bar_index`),
and `app/live_runner.py` re-fetches a fixed-size rolling window of the most
recent candles from Deriv every cycle -- that position stays roughly
constant forever once the window first fills, so it could never be
reached again regardless of how much real time passed. A symbol with an
open trade was therefore blocked from trading again for the rest of that
process's life, and the win/loss never reached the risk manager (so
Martingale streak tracking silently never saw it either). Fixed by tracking
settlement by wall-clock epoch instead of array position (`engine/
pipeline.py`, `engine/symbol_state.py`); see `tests/
test_pipeline_integration.py:test_active_trade_settles_across_a_refetched_rolling_window`
for the regression test. Separately, in-flight risk/trade state is now
persisted every cycle and resumed on restart (`data/storage.py`'s
`runtime_state` table, wired into `app/live_runner.py`), so a Railway
redeploy no longer silently forgets an open trade or resets the daily-loss/
Martingale counters.
