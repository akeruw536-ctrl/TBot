"""
Central configuration loader.

Nothing important is hardcoded elsewhere in the codebase -- every module
that needs a parameter (symbols, timeframes, model settings, risk limits,
API settings) reads it from here. This also enforces the spec's safety
rule that the system must never silently default to live trading.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml

VALID_MODES = ("research", "paper", "demo", "live")


@dataclass
class ApiConfig:
    ws_url: str                 # legacy fallback endpoint only; see execution/deriv_api.py
    # Under Deriv's current Options API (trading/v1/options, auth_mode="otp"),
    # what Deriv's dashboard calls your "App ID" is an OAuth2 client_id -- a
    # long alphanumeric string (e.g. "350V848Kr6DwMKS6qzG73"), NOT the old
    # small integer from the legacy API (1089 etc.). This was wrongly typed
    # as int and wrongly cast with int() in load_config() below until a
    # live deploy crash-looped on a real app_id -- fixed; kept as plain str.
    app_id: str
    api_token_env: str
    request_timeout_seconds: int
    max_retries: int
    auth_mode: str = "otp"               # "otp" (current Deriv "Options" API) or "legacy"
    api_base_url: str = "https://api.derivws.com"
    max_requests_per_second: int = 80

    @property
    def api_token(self) -> str | None:
        """Read the token from the environment, never from this file or a
        CLI argument -- it must not end up in shell history or logs."""
        return os.environ.get(self.api_token_env)


@dataclass
class ModelConfig:
    algorithm: str
    horizons_seconds: list[int]
    cv_splits: int
    min_samples_per_fold: int


@dataclass
class ValidationConfig:
    alpha: float
    min_samples: int


@dataclass
class FusionConfig:
    ml_weight: float = 1.0
    analogue_weight: float = 0.4
    min_analogue_count: int = 5


@dataclass
class DecisionConfig:
    min_consensus: float = 0.35
    max_anomaly_score: float = 0.97
    min_entry_quality: float = 0.45
    max_obstacle_risk: float = 0.75
    max_uncertainty_normalized: float = 0.9   # spec section 13: separate uncertainty gate from consensus strength


@dataclass
class MonteCarloConfig:
    n_sims: int = 5000
    block_size: int = 10
    # Duration menu (2026-12-29: ticks/seconds/minutes, replacing the old
    # up-to-30-minute, bar-only candidate set -- see monte_carlo/
    # tick_level.py and monte_carlo/expiry_selector.py's module docstrings).
    # candidate_horizons_bars is now capped at 5 one-minute bars (no trade
    # ever runs longer than 5 minutes); candidate_ticks/candidate_seconds
    # feed the new tick-level simulator instead. Tick-count and second
    # defaults assume Deriv's commonly documented Rise/Fall constraints for
    # synthetic indices (5-10 ticks; seconds in multiples of 15, up to 30) --
    # if a specific symbol's actual proposal constraints differ, Deriv's own
    # proposal call will reject an invalid duration/unit combination rather
    # than silently misbehaving (see execution/adapters.py), so adjust these
    # lists to match what that account/symbol actually accepts.
    candidate_horizons_bars: list = field(default_factory=lambda: [1, 2, 3, 4, 5])
    candidate_ticks: list = field(default_factory=lambda: [5, 6, 7, 8, 9, 10])
    candidate_seconds: list = field(default_factory=lambda: [15, 30])
    tick_block_size: int = 5          # bootstrap block size, in ticks (much finer than the bar block_size above)
    tick_min_block_len: int = 50      # minimum contiguous regime-matched run length, in ticks, to trust as a pool
    min_prob_to_trade: float = 0.52
    plateau_tolerance: float = 0.03


@dataclass
class RiskConfig:
    allow_martingale: bool
    max_concurrent_trades_per_symbol: int
    max_daily_loss_fraction: float
    max_consecutive_losses: int
    cooldown_after_loss_seconds: int


@dataclass
class EngineConfig:
    mode: str
    symbols: list[str]
    timeframes: list[str]
    candidate_expiries_seconds: list[int]
    api: ApiConfig
    data: dict
    features: dict
    regime: dict
    model: ModelConfig
    validation: ValidationConfig
    risk: RiskConfig
    logging: dict
    fusion: FusionConfig = field(default_factory=FusionConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    monte_carlo: MonteCarloConfig = field(default_factory=MonteCarloConfig)
    raw: dict = field(repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(
                f"config mode={self.mode!r} is not one of {VALID_MODES} -- "
                f"refusing to proceed with an unrecognized mode rather than "
                f"silently guessing one."
            )
        # NOTE: this used to reject risk.allow_martingale=True outright,
        # unconditionally, as a second independent layer alongside
        # risk/risk_manager.py's own constructor check (see that file's
        # module docstring for why it was built that way). Removed at the
        # account owner's explicit instruction to enable Martingale
        # staking (factor 1.7, level 5) for this deployment. Nothing else
        # about that original design rationale has changed -- scaling
        # stake up after a loss does not improve a strategy's expected
        # value, it only concentrates risk into a tail event. This is
        # recorded here, not scrubbed, so the history of that decision
        # isn't lost the next time this file is read.
        pass


def load_config(path: str = "config.yaml") -> EngineConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)

    api = ApiConfig(**raw["api"])
    # DERIV_APP_ID, if set, overrides config.yaml's api.app_id -- lets a
    # deployment use its own registered Deriv app without editing a
    # committed file. Kept as a plain string, not cast to int: see
    # ApiConfig.app_id's comment above for why.
    if os.environ.get("DERIV_APP_ID"):
        api.app_id = os.environ["DERIV_APP_ID"]
    model = ModelConfig(**raw["model"])
    validation = ValidationConfig(**raw["validation"])
    risk = RiskConfig(**raw["risk"])
    fusion = FusionConfig(**raw["fusion"]) if "fusion" in raw else FusionConfig()
    decision = DecisionConfig(**raw["decision"]) if "decision" in raw else DecisionConfig()
    monte_carlo = MonteCarloConfig(**raw["monte_carlo"]) if "monte_carlo" in raw else MonteCarloConfig()

    # ENGINE_MODE, if set, overrides config.yaml's mode -- this is what lets
    # a deployed environment (Railway) switch research/paper/demo/live via
    # an environment variable instead of editing and redeploying a
    # committed file. config.yaml's own value stays "research" as the
    # checked-in default either way, so a deploy with no ENGINE_MODE set
    # never silently ends up in anything riskier than config.yaml says.
    mode = os.environ.get("ENGINE_MODE", raw["mode"])

    return EngineConfig(
        mode=mode,
        symbols=raw["symbols"],
        timeframes=raw["timeframes"],
        candidate_expiries_seconds=raw["candidate_expiries_seconds"],
        api=api,
        data=raw["data"],
        features=raw["features"],
        regime=raw["regime"],
        model=model,
        validation=validation,
        risk=risk,
        logging=raw["logging"],
        fusion=fusion,
        decision=decision,
        monte_carlo=monte_carlo,
        raw=raw,
    )


def require_live_opt_in(cfg: EngineConfig) -> None:
    """Call this at the top of any code path that would place a real-money
    order. Live mode must be an explicit, deliberate configuration choice,
    never a fallback or default -- see spec section 60."""
    if cfg.mode != "live":
        raise RuntimeError(
            f"Refusing to execute a live order: config mode is {cfg.mode!r}, "
            f"not 'live'. Set mode: live in config.yaml explicitly to enable "
            f"real-money execution."
        )
