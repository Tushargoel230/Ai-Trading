from __future__ import annotations

import os

import pytest

from agents.risk_agent import PortfolioState, RiskAgent
from strategies.signal_types import TradeSignal
from agents.prediction_agent import PredictionResult
from infra.config_loader import Settings, TradingViewSettings
from infra.config_loader import LoggingSettings, PipelineSettings, DataSettings, CacheSettings, BrokersSettings, ModelsSettings, RiskSettings, UniverseSettings


def _settings() -> Settings:
    return Settings(
        logging=LoggingSettings(level="INFO", json=True),
        pipeline=PipelineSettings(interval_seconds=1, max_cycles=1),
        paper_trading=True,
        tradingview=TradingViewSettings(webhook_url="http://localhost/webhook", timeout_seconds=1.0),
        data=DataSettings(),
        cache=CacheSettings(enabled=False),
        brokers=BrokersSettings(),
        models=ModelsSettings(),
        risk=RiskSettings(max_position_fraction=0.1, max_portfolio_fraction=0.2, drawdown_stop_fraction=0.2, min_confidence=0.55),
        universe=UniverseSettings(items=[]),
    )


@pytest.mark.asyncio
async def test_risk_agent_scales_position_and_gates_low_confidence() -> None:
    settings = _settings()
    agent = RiskAgent(settings=settings)
    portfolio = PortfolioState(
        current_drawdown_fraction=0.0,
        portfolio_value=100000.0,
        current_position_fractions={"ETHUSDT": 0.02},
        correlation_by_symbol_pair={},
    )

    trade = TradeSignal.from_direction(
        symbol="BTCUSDT",
        asset_class="crypto",
        direction="long",
        strategy="crypto_momentum",
        confidence=0.9,
        expected_return=0.02,
        risk={"volatility": 0.1},
    )

    pred = PredictionResult(
        symbol="BTCUSDT",
        probability_up=0.72,
        expected_return=0.03,
        confidence=0.9,
        model_used="heuristic",
        features={"volatility": 0.1},
    )

    assessment = agent.assess(trade_signal=trade, prediction=pred, portfolio=portfolio, metrics=None)
    assert assessment.position_fraction >= 0.0
    assert assessment.position_fraction <= settings.risk.max_position_fraction
    assert assessment.risk_off is False or assessment.risk_flags == []

    # Low confidence should force risk off.
    pred_low = pred.model_copy(update={"confidence": 0.1})
    assessment_low = agent.assess(trade_signal=trade, prediction=pred_low, portfolio=portfolio, metrics=None)
    assert assessment_low.position_fraction == 0.0
    assert assessment_low.risk_off is True

