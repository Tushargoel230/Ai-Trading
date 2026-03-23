from __future__ import annotations

from datetime import datetime, timezone

import pytest

from agents.research_agent import ResearchAgent
from data_layer.models import MacroIndicator, NormalizedMarketSnapshot, SentimentItem
from agents.scan_agent import MarketSignal
from data_layer.models import OHLCVSeries, OHLCVBar


def _make_snapshot() -> NormalizedMarketSnapshot:
    bars = [
        OHLCVBar(
            ts=datetime.now(tz=timezone.utc),
            open=1.0,
            high=1.1,
            low=0.9,
            close=1.05,
            volume=1000.0,
        )
    ]
    series = OHLCVSeries(symbol="AAPL", asset_class="equity", timeframe="1h", bars=bars)
    sentiment = [
        SentimentItem(source="reddit", ts=datetime.now(tz=timezone.utc), text="strong growth profit", sentiment_score=1.0),
        SentimentItem(source="rss", ts=datetime.now(tz=timezone.utc), text="weak decline risk", sentiment_score=-1.0),
    ]
    macro = [
        MacroIndicator(name="CPIAUCSL", ts=datetime.now(tz=timezone.utc), value=3.2),
    ]
    return NormalizedMarketSnapshot(
        symbol="AAPL",
        asset_class="equity",
        timeframe="1h",
        ohlcv=series,
        orderbook=None,
        sentiment=sentiment,
        macro=macro,
    )


@pytest.mark.asyncio
async def test_research_agent_builds_narrative() -> None:
    snap = _make_snapshot()
    market_signal = MarketSignal(
        symbol="AAPL",
        asset_class="equity",
        timeframe="1h",
        score=0.3,
        recommended_strategy="earnings_drift",
        features={"rsi": 55.0, "macd_hist": 0.01, "vwap_dist": 0.02, "volatility": 0.1, "volume_spike": 1.2, "breakout_score": 0.0, "orderbook_imbalance": 0.0},
    )

    agent = ResearchAgent()
    res = await agent.run(snapshot=snap, market_signal=market_signal)
    assert res.symbol == "AAPL"
    # sentiment_score should be mean of [1.0, -1.0]
    assert abs(res.sentiment_score - 0.0) < 1e-9
    assert "appears" in res.narrative
    assert "Macro context" in res.narrative

