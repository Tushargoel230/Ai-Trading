from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from agents.prediction_agent import PredictionAgent, PredictionResult
from agents.scan_agent import MarketSignal
from data_layer.models import OHLCVBar, OHLCVSeries, MacroIndicator, NormalizedMarketSnapshot, SentimentItem
from models.inference import ModelManager


def _make_snapshot() -> NormalizedMarketSnapshot:
    start = datetime.now(tz=timezone.utc) - timedelta(hours=5)
    bars: list[OHLCVBar] = []
    price = 100.0
    for i in range(60):
        ts = start + timedelta(minutes=i)
        price = price + 0.1
        bars.append(
            OHLCVBar(
                ts=ts,
                open=price - 0.05,
                high=price + 0.05,
                low=price - 0.1,
                close=price,
                volume=1000.0 + i,
            )
        )
    series = OHLCVSeries(symbol="BTCUSDT", asset_class="crypto", timeframe="1h", bars=bars)
    sentiment = [
        SentimentItem(source="reddit", ts=datetime.now(tz=timezone.utc), text="bullish", sentiment_score=0.8),
        SentimentItem(source="rss", ts=datetime.now(tz=timezone.utc), text="growth", sentiment_score=0.2),
    ]
    macro = [MacroIndicator(name="DFF", ts=datetime.now(tz=timezone.utc), value=5.1)]
    return NormalizedMarketSnapshot(
        symbol="BTCUSDT",
        asset_class="crypto",
        timeframe="1h",
        ohlcv=series,
        orderbook=None,
        sentiment=sentiment,
        macro=macro,
    )


@pytest.mark.asyncio
async def test_prediction_agent_uses_heuristic_when_models_missing() -> None:
    snap = _make_snapshot()
    market_signal = MarketSignal(
        symbol="BTCUSDT",
        asset_class="crypto",
        timeframe="1h",
        score=0.1,
        recommended_strategy="momentum",
        features={"vwap_dist": 0.02, "macd_hist": 0.01, "rsi": 50.0, "volatility": 0.05, "volume_spike": 1.0, "breakout_score": 0.0, "orderbook_imbalance": 0.0},
        indicators={},
    )

    mm = ModelManager(classifier_path="does/not/exist_classifier.joblib", regressor_path="does/not/exist_regressor.joblib")
    agent = PredictionAgent(model_manager=mm)
    res = await agent.run(snapshot=snap, market_signal=market_signal, research=None)

    assert isinstance(res, PredictionResult)
    assert 0.0 <= res.probability_up <= 1.0
    assert isinstance(res.expected_return, float)
    assert res.confidence >= 0.0 and res.confidence <= 1.0

