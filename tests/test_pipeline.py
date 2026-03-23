from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from agents.postmortem_agent import PostmortemAgent
from agents.prediction_agent import PredictionAgent, PredictionResult
from agents.prediction_agent import PredictionResult as PredRes
from agents.research_agent import ResearchAgent, ResearchResult
from agents.risk_agent import PortfolioState, RiskAgent
from data_layer.models import OHLCVBar, OHLCVSeries, NormalizedMarketSnapshot
from execution.execution_engine import ExecutionEngine
from execution.tradingview_bridge import TradingViewBridge
from infra.config_loader import (
    BrokersAlpacaSettings,
    BrokersBinanceSettings,
    BrokersSettings,
    CacheSettings,
    DataSettings,
    LoggingSettings,
    ModelsSettings,
    PipelineSettings,
    RiskSettings,
    Settings,
    TradingViewSettings,
    UniverseSettings,
    UniverseItem,
)
from orchestrator.pipeline import TradingPipeline
from strategies.signal_types import TradeSignal
from agents.scan_agent import MarketSignal


class DummyCloseSession:
    async def close(self) -> None:
        return


class DummyBridge:
    def __init__(self) -> None:
        self.sent: list[dict[str, object]] = []

    async def send_webhook(self, *, signal: TradeSignal) -> None:
        self.sent.append({"symbol": signal.symbol, "action": signal.action, "strategy": signal.strategy, "confidence": signal.confidence})


class DummyPostmortemAgent:
    def __init__(self) -> None:
        self.called = False
        self.outcomes = []

    async def run(self, outcomes):
        self.called = True
        self.outcomes = outcomes


class DummyResearchAgent:
    async def run(self, *, snapshot: NormalizedMarketSnapshot, market_signal: MarketSignal) -> ResearchResult:
        if snapshot.symbol == "BTCUSDT":
            return ResearchResult(symbol=snapshot.symbol, sentiment_score=0.2, narrative="btc narrative", sources=[], macro_summary={})
        return ResearchResult(symbol=snapshot.symbol, sentiment_score=0.6, narrative="aapl narrative", sources=[], macro_summary={})


class DummyPredictionAgent:
    async def run(self, *, snapshot: NormalizedMarketSnapshot, market_signal: MarketSignal, research: ResearchResult | None) -> PredictionResult:
        if snapshot.symbol == "BTCUSDT":
            return PredictionResult(symbol=snapshot.symbol, probability_up=0.8, expected_return=0.02, confidence=0.9, model_used="heuristic", features={"volatility": 0.1})
        return PredictionResult(symbol=snapshot.symbol, probability_up=0.6, expected_return=0.01, confidence=0.9, model_used="heuristic", features={"volatility": 0.1})


def _mk_bars(*, close: float) -> list[OHLCVBar]:
    start = datetime.now(tz=timezone.utc) - timedelta(hours=3)
    bars: list[OHLCVBar] = []
    price = close
    for i in range(60):
        ts = start + timedelta(minutes=i)
        bars.append(OHLCVBar(ts=ts, open=price, high=price * 1.01, low=price * 0.99, close=price, volume=1000.0))
    return bars


def _mk_snapshot(symbol: str, asset_class: str, timeframe: str) -> NormalizedMarketSnapshot:
    series = OHLCVSeries(symbol=symbol, asset_class=asset_class, timeframe=timeframe, bars=_mk_bars(close=100.0))
    return NormalizedMarketSnapshot(symbol=symbol, asset_class=asset_class, timeframe=timeframe, ohlcv=series, orderbook=None, sentiment=[], macro=[])


@pytest.mark.asyncio
async def test_pipeline_one_cycle_paper_mode_executes_and_calls_postmortem(monkeypatch) -> None:
    bridge = DummyBridge()
    postmortem = DummyPostmortemAgent()

    settings = Settings(
        logging=LoggingSettings(level="INFO", json=False),
        pipeline=PipelineSettings(interval_seconds=0, max_cycles=1),
        paper_trading=True,
        tradingview=TradingViewSettings(webhook_url="http://localhost/webhook", timeout_seconds=1.0),
        data=DataSettings(),
        cache=CacheSettings(enabled=False),
        brokers=BrokersSettings(
            binance=BrokersBinanceSettings(),
            alpaca=BrokersAlpacaSettings(),
        ),
        models=ModelsSettings(),
        risk=RiskSettings(max_position_fraction=0.1, max_portfolio_fraction=0.2, drawdown_stop_fraction=0.2, min_confidence=0.55),
        universe=UniverseSettings(
            items=[
                UniverseItem(symbol="BTCUSDT", asset_class="crypto", timeframe="1h", preferred_exchange="binance"),
                UniverseItem(symbol="AAPL", asset_class="equity", timeframe="1h", preferred_exchange="yahoo"),
            ]
        ),
    )

    pipeline = TradingPipeline(settings=settings)

    # Monkeypatch snapshot builder + scanner.
    import orchestrator.pipeline as pipeline_module

    async def fake_build_snapshot(*, item, crypto_client, stock_client, sentiment_client, macro_client):
        return _mk_snapshot(item.symbol, item.asset_class, item.timeframe)

    async def fake_scan_snapshot(snap: NormalizedMarketSnapshot):
        if snap.symbol == "BTCUSDT":
            return [
                MarketSignal(
                    symbol="BTCUSDT",
                    asset_class="crypto",
                    timeframe="1h",
                    score=0.5,
                    recommended_strategy="momentum",
                    features={"macd_hist": 0.01, "volume_spike": 1.5, "rsi": 55.0, "vwap_dist": 0.01, "volatility": 0.05, "breakout_score": 0.0, "orderbook_imbalance": 0.0},
                    indicators={},
                )
            ]
        return [
            MarketSignal(
                symbol="AAPL",
                asset_class="equity",
                timeframe="1h",
                score=0.3,
                recommended_strategy="earnings_drift",
                features={"volatility": 0.1, "rsi": 55.0, "macd_hist": 0.01, "vwap_dist": 0.0, "volume_spike": 1.1, "breakout_score": 0.0, "orderbook_imbalance": 0.0},
                indicators={},
            )
        ]

    monkeypatch.setattr(pipeline_module, "_build_snapshot", fake_build_snapshot)
    monkeypatch.setattr(pipeline_module, "scan_snapshot", fake_scan_snapshot)

    async def fake_create_components():
        session = DummyCloseSession()
        dummy_client = object()
        risk_agent = RiskAgent(settings=settings)
        execution_engine = ExecutionEngine(paper_trading=True, tradingview_bridge=bridge, brokers_by_asset_class=None)
        portfolio_state = PortfolioState(
            current_drawdown_fraction=0.0,
            portfolio_value=100000.0,
            current_position_fractions={},
            correlation_by_symbol_pair={},
        )
        return (
            session,
            dummy_client,
            dummy_client,
            dummy_client,
            dummy_client,
            risk_agent,
            execution_engine,
            DummyResearchAgent(),
            DummyPredictionAgent(),
            postmortem,
            portfolio_state,
        )

    monkeypatch.setattr(pipeline, "_create_components", fake_create_components)

    await pipeline.run_forever()

    assert bridge.sent, "Expected at least one webhook send"
    assert postmortem.called, "Postmortem should be called after the cycle"
    assert len(postmortem.outcomes) == len(bridge.sent)

