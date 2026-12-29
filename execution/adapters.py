"""
Execution Adapters (spec section 33): PaperExecution / DemoExecution /
LiveExecution all expose the SAME interface, so the decision engine (engine/
pipeline.py) never needs to know or care which one it's talking to --
`submit(decision)` and `check_settlement(order)` mean the same thing in
every mode.

DemoExecution and LiveExecution wrap execution/deriv_api.py's DerivClient,
which is UNVALIDATED against a live socket in this environment (the
sandbox's network policy blocks api.derivws.com -- see README). They are
implemented completely and correctly as far as static review can establish,
but have never actually been exercised end-to-end here. PaperExecution has
no such caveat: it's pure local simulation and is exactly what
engine/pipeline.py's step() function already does, refactored behind this
common interface for reuse by a true live-streaming paper-mode loop (as
opposed to the batch-style backtest in app/pipeline_backtest.py, which
settles trades directly against a known historical close-price array rather
than through this adapter).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.config import EngineConfig, require_live_opt_in
from decision.trade_object import TradeDecision
from execution.deriv_api import DerivClient, BuyAmbiguousError


@dataclass
class OrderHandle:
    decision: TradeDecision
    broker_contract_id: str | None   # None in paper mode -- there is no real contract
    submitted_at: float


@dataclass
class SettlementResult:
    order: OrderHandle
    won: bool | None       # None if not yet settled
    pnl: float | None
    settled: bool


class ExecutionAdapter(ABC):
    @abstractmethod
    async def submit(self, decision: TradeDecision) -> OrderHandle:
        ...

    @abstractmethod
    async def check_settlement(self, order: OrderHandle) -> SettlementResult:
        ...


class PaperExecution(ExecutionAdapter):
    """Pure local simulation -- no network, no broker involved. Settlement
    must be driven externally (e.g. by a live tick/candle feed arriving and
    the caller comparing price against the order's entry) since there is no
    real contract to poll; `check_settlement` here is a no-op placeholder
    that always reports "not yet settled" -- actual settlement logic for
    streaming paper mode belongs to whatever feeds this adapter ticks,
    mirroring how a real broker's asynchronous settlement would work."""

    def __init__(self):
        self._orders: list[OrderHandle] = []

    async def submit(self, decision: TradeDecision) -> OrderHandle:
        import time
        order = OrderHandle(decision=decision, broker_contract_id=None, submitted_at=time.time())
        self._orders.append(order)
        return order

    async def check_settlement(self, order: OrderHandle) -> SettlementResult:
        return SettlementResult(order=order, won=None, pnl=None, settled=False)


class DemoExecution(ExecutionAdapter):
    """Wraps execution/deriv_api.py's DerivClient against Deriv's DEMO
    account. UNVALIDATED in this environment (see module docstring) --
    implemented against Deriv's documented API shape and this project's own
    prior QE connection layer, but never exercised against a live socket."""

    def __init__(self, client: DerivClient, currency: str = "USD"):
        self.client = client
        self.currency = currency

    async def submit(self, decision: TradeDecision) -> OrderHandle:
        import time
        # 2026-12-29: duration/duration_unit now come straight from the
        # decision's own resolved duration (ticks/seconds/minutes -- see
        # monte_carlo/expiry_selector.py's cross-unit "shortest qualifying"
        # selection) instead of being hardcoded to minutes. Deriv's own unit
        # codes ("t"/"s"/"m") are exactly the codes used internally
        # throughout this project, so no translation is needed.
        # execution/deriv_api.py's request_rise_fall_proposal already
        # accepted an arbitrary duration_unit at the wire-protocol level;
        # this call site was the only thing still hardcoding "m".
        duration_unit = decision.selected_expiry_unit or "m"
        duration = max(1, (decision.selected_expiry_count or 5))
        proposal = await self.client.request_rise_fall_proposal(
            symbol=decision.symbol, contract_type=decision.direction, duration=duration,
            duration_unit=duration_unit, stake=decision.stake, currency=self.currency,
        )
        proposal_id = proposal.get("id")
        price = proposal.get("ask_price", decision.stake)
        try:
            buy_result = await self.client.buy_contract(proposal_id, price)
            contract_id = str(buy_result.get("contract_id", proposal_id))
        except BuyAmbiguousError:
            # Per execution/deriv_api.py's contract: reconcile via portfolio()
            # rather than retry. Surface this clearly rather than silently
            # treating it as a normal submission.
            contract_id = None
        return OrderHandle(decision=decision, broker_contract_id=contract_id, submitted_at=time.time())

    async def check_settlement(self, order: OrderHandle) -> SettlementResult:
        if order.broker_contract_id is None:
            # Ambiguous buy -- caller should reconcile via self.client.portfolio()
            # before assuming anything about this order; nothing to check here.
            return SettlementResult(order=order, won=None, pnl=None, settled=False)
        contract = await self.client.get_contract(order.broker_contract_id)
        if not contract.get("is_sold"):
            return SettlementResult(order=order, won=None, pnl=None, settled=False)
        profit = float(contract.get("profit", 0.0))
        return SettlementResult(order=order, won=profit > 0, pnl=profit, settled=True)


class LiveExecution(DemoExecution):
    """Identical to DemoExecution except it refuses to construct unless the
    engine config has mode="live" explicitly set -- spec section 60's "must
    not default to live" enforced at the one place real-money orders would
    actually be placed, not just at config-load time."""

    def __init__(self, client: DerivClient, cfg: EngineConfig, currency: str = "USD"):
        require_live_opt_in(cfg)
        super().__init__(client, currency=currency)
