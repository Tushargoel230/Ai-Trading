from __future__ import annotations

from typing import Optional

from agents.prediction_agent import PredictionResult
from agents.research_agent import ResearchResult
from agents.scan_agent import MarketSignal
from strategies.signal_types import TradeSignal


def earnings_drift_strategy(
    *,
    symbol: str,
    prediction: PredictionResult,
    market_signal: MarketSignal,
    research: Optional[ResearchResult],
    strategy_name: str = "equity_earnings_drift",
) -> TradeSignal:
    conf = float(prediction.confidence)
    exp_ret = float(prediction.expected_return)
    sentiment = float(research.sentiment_score) if research is not None else 0.0

    # Drift policy: if model expects upward move and sentiment is positive, buy; vice versa.
    wants_long = exp_ret > 0 and prediction.probability_up > 0.55 and sentiment > 0
    wants_short = exp_ret < 0 and prediction.probability_up < 0.45 and sentiment < 0

    if not (wants_long or wants_short):
        return TradeSignal.from_direction(
            symbol=symbol,
            asset_class="equity",
            direction="hold",
            strategy=strategy_name,
            confidence=conf,
        )

    direction = "long" if wants_long else "short"
    risk_meta = {
        "sentiment_score": sentiment,
        "expected_return": exp_ret,
        "probability_up": prediction.probability_up,
        "volatility": market_signal.features.get("volatility", None),
    }
    return TradeSignal.from_direction(
        symbol=symbol,
        asset_class="equity",
        direction=direction,  # type: ignore[arg-type]
        strategy=strategy_name,
        confidence=conf,
        expected_return=exp_ret,
        narrative=research.narrative if research is not None else None,
        risk=risk_meta,
    )


def breakout_strategy(
    *,
    symbol: str,
    prediction: PredictionResult,
    market_signal: MarketSignal,
    research: Optional[ResearchResult],
    strategy_name: str = "equity_breakout",
) -> TradeSignal:
    conf = float(prediction.confidence)
    exp_ret = float(prediction.expected_return)
    breakout_score = float(market_signal.features.get("breakout_score", 0.0))
    volume_spike = float(market_signal.features.get("volume_spike", 1.0))
    macd_hist = float(market_signal.features.get("macd_hist", 0.0))

    wants_long = breakout_score > 0.5 and macd_hist > 0 and prediction.probability_up > 0.52 and exp_ret > 0
    wants_short = breakout_score < -0.5 and macd_hist < 0 and prediction.probability_up < 0.48 and exp_ret < 0

    if not (wants_long or wants_short):
        return TradeSignal.from_direction(
            symbol=symbol,
            asset_class="equity",
            direction="hold",
            strategy=strategy_name,
            confidence=conf,
        )

    direction = "long" if wants_long else "short"
    risk_meta = {
        "breakout_score": breakout_score,
        "volume_spike": volume_spike,
        "macd_hist": macd_hist,
        "expected_return": exp_ret,
    }
    return TradeSignal.from_direction(
        symbol=symbol,
        asset_class="equity",
        direction=direction,  # type: ignore[arg-type]
        strategy=strategy_name,
        confidence=conf,
        expected_return=exp_ret,
        narrative=research.narrative if research is not None else None,
        risk=risk_meta,
    )


def choose_best_equity_strategy(
    *,
    symbol: str,
    prediction: PredictionResult,
    market_signal: MarketSignal,
    research: Optional[ResearchResult],
) -> TradeSignal:
    s1 = earnings_drift_strategy(symbol=symbol, prediction=prediction, market_signal=market_signal, research=research)
    s2 = breakout_strategy(symbol=symbol, prediction=prediction, market_signal=market_signal, research=research)
    if s1.direction == "hold" and s2.direction == "hold":
        return s1 if s1.confidence >= s2.confidence else s2
    if s1.direction != "hold" and s2.direction != "hold":
        return s1 if s1.confidence >= s2.confidence else s2
    return s1 if s1.direction != "hold" else s2

