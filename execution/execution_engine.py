from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from execution.broker_base import Broker
from execution.order_tracker import TradeOutcome
from execution.tradingview_bridge import TradingViewBridge
from infra.logging import get_logger
from infra.retry import async_retry
from agents.prediction_agent import PredictionResult
from agents.risk_agent import PortfolioState, RiskAssessment
from strategies.signal_types import TradeSignal


logger = get_logger(__name__)


@dataclass
class ExecutionEngine:
    paper_trading: bool
    tradingview_bridge: TradingViewBridge
    brokers_by_asset_class: dict[str, Broker] | None = None
    default_portfolio_value: float = 100_000.0
    execution_price_source: str = "last_close"

    async def execute(
        self,
        *,
        trade_signal: TradeSignal,
        risk: RiskAssessment,
        prediction: PredictionResult,
        execution_price: float,
        portfolio: Optional[PortfolioState] = None,
    ) -> TradeOutcome:
        if trade_signal.direction == "hold" or risk.position_fraction <= 0:
            return TradeOutcome(
                symbol=trade_signal.symbol,
                asset_class=trade_signal.asset_class,
                strategy=trade_signal.strategy,
                direction=trade_signal.direction,  # type: ignore[arg-type]
                action=trade_signal.action if trade_signal.action != "hold" else "buy",  # type: ignore[typeddict-item]
                quantity=0.0,
                status="rejected",
                failure_reason="hold_or_zero_sizing",
            )

        if self.paper_trading:
            await self.tradingview_bridge.send_webhook(signal=trade_signal)
            return TradeOutcome(
                symbol=trade_signal.symbol,
                asset_class=trade_signal.asset_class,
                strategy=trade_signal.strategy,
                direction=trade_signal.direction,  # type: ignore[typeddict-item]
                action=trade_signal.action,  # type: ignore[typeddict-item]
                quantity=float(risk.position_fraction),
                probability_up=prediction.probability_up,
                expected_return=prediction.expected_return,
                confidence=prediction.confidence,
                risk_flags=risk.risk_flags,
                status="paper_submitted",
            )

        if not self.brokers_by_asset_class:
            raise ValueError("paper_trading is false but no broker adapters were configured")

        # Live quantity sizing: use risk.position_fraction * portfolio_value / execution_price.
        portfolio_value = self.default_portfolio_value
        if portfolio is not None and portfolio.portfolio_value:
            portfolio_value = portfolio.portfolio_value
        else:
            try:
                bal = await self.broker.get_balance()
                if isinstance(bal, dict):
                    # Alpaca returns { equity: ... } for account balance.
                    portfolio_value = float(bal.get("equity") or bal.get("portfolio_value") or portfolio_value)
            except Exception:
                logger.exception("Failed to fetch live portfolio value; using default", extra={"extra": {"fallback": portfolio_value}})

        quantity = float((risk.position_fraction * portfolio_value) / max(execution_price, 1e-12))
        quantity = float(np.floor(quantity * 1e6) / 1e6)
        if quantity <= 0:
            return TradeOutcome(
                symbol=trade_signal.symbol,
                asset_class=trade_signal.asset_class,
                strategy=trade_signal.strategy,
                direction=trade_signal.direction,  # type: ignore[arg-type]
                action=trade_signal.action,  # type: ignore[arg-type]
                quantity=0.0,
                status="rejected",
                failure_reason="computed_quantity_non_positive",
            )

        outcome = await self._place_live_order(
            trade_signal=trade_signal,
            risk=risk,
            prediction=prediction,
            quantity=quantity,
        )
        return outcome

    @async_retry(attempts=4)
    async def _place_live_order(
        self,
        *,
        trade_signal: TradeSignal,
        risk: RiskAssessment,
        prediction: PredictionResult,
        quantity: float,
    ) -> TradeOutcome:
        broker = None
        if self.brokers_by_asset_class:
            broker = self.brokers_by_asset_class.get(trade_signal.asset_class)
        if broker is None:
            raise ValueError(f"No broker adapter configured for asset_class={trade_signal.asset_class}")

        side = trade_signal.action
        if side not in {"buy", "sell"}:
            raise ValueError(f"TradeSignal action must be buy/sell for live execution; got {side}")

        broker_resp = await broker.place_order(
            symbol=trade_signal.symbol,
            side=side,
            quantity=quantity,
            order_type="market",
            client_order_id=None,
            metadata={"strategy": trade_signal.strategy, "risk_flags": risk.risk_flags},
        )

        broker_order_id = None
        if isinstance(broker_resp, dict):
            broker_order_id = broker_resp.get("id") or broker_resp.get("order_id") or broker_resp.get("client_order_id")

        return TradeOutcome(
            symbol=trade_signal.symbol,
            asset_class=trade_signal.asset_class,
            strategy=trade_signal.strategy,
            direction=trade_signal.direction,  # type: ignore[arg-type]
            action=trade_signal.action,  # type: ignore[arg-type]
            quantity=quantity,
            probability_up=prediction.probability_up,
            expected_return=prediction.expected_return,
            confidence=prediction.confidence,
            risk_flags=risk.risk_flags,
            status="submitted",
            broker_order_id=str(broker_order_id) if broker_order_id else None,
        )

