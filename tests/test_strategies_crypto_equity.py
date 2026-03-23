from __future__ import annotations

import pytest

from agents.prediction_agent import PredictionResult
from agents.scan_agent import MarketSignal
from strategies.crypto_strategy import mean_reversion_strategy, momentum_strategy
from strategies.equity_strategy import breakout_strategy, earnings_drift_strategy


def _pred(prob_up: float, exp_ret: float, conf: float) -> PredictionResult:
    return PredictionResult(
        symbol="BTCUSDT",
        probability_up=prob_up,
        expected_return=exp_ret,
        confidence=conf,
        model_used="heuristic",
        features={},
    )


def test_crypto_momentum_strategy_long() -> None:
    pred = PredictionResult(symbol="BTCUSDT", probability_up=0.8, expected_return=0.02, confidence=0.9, features={})
    market_signal = MarketSignal(
        symbol="BTCUSDT",
        asset_class="crypto",
        timeframe="1h",
        score=0.5,
        recommended_strategy="momentum",
        features={"macd_hist": 0.01, "volume_spike": 2.0, "rsi": 55.0, "vwap_dist": 0.01, "breakout_score": 0.0, "orderbook_imbalance": 0.0, "volatility": 0.05, "volume_spike": 2.0},
        indicators={},
    )
    res = momentum_strategy(symbol="BTCUSDT", prediction=pred, market_signal=market_signal, research=None)
    assert res.direction == "long"
    assert res.action == "buy"


def test_crypto_mean_reversion_strategy_short() -> None:
    pred = PredictionResult(symbol="BTCUSDT", probability_up=0.2, expected_return=-0.01, confidence=0.9, features={})
    market_signal = MarketSignal(
        symbol="BTCUSDT",
        asset_class="crypto",
        timeframe="1h",
        score=-0.2,
        recommended_strategy="mean_reversion",
        features={"rsi": 75.0, "vwap_dist": 0.03, "macd_hist": -0.01, "volume_spike": 1.0, "breakout_score": 0.0, "orderbook_imbalance": 0.0, "volatility": 0.05},
        indicators={},
    )
    res = mean_reversion_strategy(symbol="BTCUSDT", prediction=pred, market_signal=market_signal, research=None)
    assert res.direction == "short"
    assert res.action == "sell"


def test_equity_breakout_strategy_buy() -> None:
    pred = PredictionResult(symbol="AAPL", probability_up=0.6, expected_return=0.01, confidence=0.8, model_used="heuristic", features={})
    market_signal = MarketSignal(
        symbol="AAPL",
        asset_class="equity",
        timeframe="1h",
        score=0.5,
        recommended_strategy="breakout",
        features={"breakout_score": 0.7, "volume_spike": 1.5, "macd_hist": 0.02, "rsi": 60.0, "vwap_dist": 0.01, "volatility": 0.1, "orderbook_imbalance": 0.0},
        indicators={},
    )
    res = breakout_strategy(symbol="AAPL", prediction=pred, market_signal=market_signal, research=None)
    assert res.direction == "long"
    assert res.action == "buy"


def test_equity_earnings_drift_strategy_hold_when_not_aligned() -> None:
    pred = PredictionResult(symbol="AAPL", probability_up=0.52, expected_return=0.0, confidence=0.7, model_used="heuristic", features={})
    market_signal = MarketSignal(
        symbol="AAPL",
        asset_class="equity",
        timeframe="1h",
        score=0.0,
        recommended_strategy="earnings_drift",
        features={"rsi": 55.0, "macd_hist": 0.01, "vwap_dist": 0.0, "volatility": 0.1, "volume_spike": 1.0, "breakout_score": 0.0, "orderbook_imbalance": 0.0},
        indicators={},
    )
    res = earnings_drift_strategy(symbol="AAPL", prediction=pred, market_signal=market_signal, research=None)
    assert res.direction == "hold"
    assert res.action == "hold"

