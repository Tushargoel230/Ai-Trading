from __future__ import annotations

import pytest

from agents.prediction_agent import PredictionResult
from agents.risk_agent import PortfolioState
from execution.execution_engine import ExecutionEngine
from strategies.signal_types import TradeSignal


class DummyTradingViewBridge:
    def __init__(self) -> None:
        self.sent: list[dict[str, object]] = []

    async def send_webhook(self, *, signal: TradeSignal) -> None:
        self.sent.append(
            {
                "symbol": signal.symbol,
                "action": signal.action,
                "confidence": signal.confidence,
                "strategy": signal.strategy,
            }
        )


class DummyBroker:
    def __init__(self) -> None:
        self.orders: list[dict[str, object]] = []

    async def place_order(self, *, symbol: str, side: str, quantity: float, **kwargs) -> dict[str, object]:
        self.orders.append({"symbol": symbol, "side": side, "quantity": quantity, **kwargs})
        return {"id": "order-1"}

    async def cancel_order(self, *, order_id: str, symbol: str | None = None) -> dict[str, object]:
        return {"id": order_id}

    async def get_positions(self) -> dict[str, object]:
        return {}

    async def get_balance(self) -> dict[str, object]:
        return {"equity": 100000.0}


@pytest.mark.asyncio
async def test_execution_engine_paper_trading_sends_webhook() -> None:
    bridge = DummyTradingViewBridge()
    engine = ExecutionEngine(paper_trading=True, tradingview_bridge=bridge, brokers_by_asset_class=None)

    trade = TradeSignal.from_direction(
        symbol="BTCUSDT",
        asset_class="crypto",
        direction="long",
        strategy="crypto_momentum",
        confidence=0.8,
        expected_return=0.02,
    )
    pred = PredictionResult(
        symbol="BTCUSDT",
        probability_up=0.8,
        expected_return=0.02,
        confidence=0.8,
        model_used="heuristic",
        features={},
    )
    # RiskAssessment is a pydantic model inside risk_agent; easiest to construct via assess in other tests.
    from agents.risk_agent import RiskAssessment

    risk = RiskAssessment(
        symbol=trade.symbol,
        strategy=trade.strategy,
        direction=trade.direction,
        position_fraction=0.05,
        max_position_fraction=0.1,
        max_portfolio_fraction=0.2,
        risk_off=False,
        risk_flags=[],
    )

    outcome = await engine.execute(trade_signal=trade, risk=risk, prediction=pred, execution_price=50000.0, portfolio=None)
    assert outcome.status == "paper_submitted"
    assert len(bridge.sent) == 1
    assert bridge.sent[0]["symbol"] == "BTCUSDT"
    assert float(outcome.quantity) == 0.05


@pytest.mark.asyncio
async def test_execution_engine_live_places_order_for_asset_class() -> None:
    broker = DummyBroker()
    engine = ExecutionEngine(paper_trading=False, tradingview_bridge=DummyTradingViewBridge(), brokers_by_asset_class={"crypto": broker})

    trade = TradeSignal.from_direction(
        symbol="BTCUSDT",
        asset_class="crypto",
        direction="long",
        strategy="crypto_momentum",
        confidence=0.8,
        expected_return=0.02,
    )
    pred = PredictionResult(
        symbol="BTCUSDT",
        probability_up=0.8,
        expected_return=0.02,
        confidence=0.8,
        model_used="heuristic",
        features={},
    )
    from agents.risk_agent import RiskAssessment

    risk = RiskAssessment(
        symbol=trade.symbol,
        strategy=trade.strategy,
        direction=trade.direction,
        position_fraction=0.05,
        max_position_fraction=0.1,
        max_portfolio_fraction=0.2,
        risk_off=False,
        risk_flags=[],
    )

    portfolio = PortfolioState(
        current_drawdown_fraction=0.0,
        portfolio_value=100000.0,
        current_position_fractions={},
        correlation_by_symbol_pair={},
    )

    outcome = await engine.execute(
        trade_signal=trade,
        risk=risk,
        prediction=pred,
        execution_price=20000.0,
        portfolio=portfolio,
    )
    assert outcome.status == "submitted"
    assert outcome.broker_order_id == "order-1"
    assert len(broker.orders) == 1

