from __future__ import annotations

from typing import Optional

from agents.prediction_agent import PredictionResult
from agents.research_agent import ResearchResult
from agents.scan_agent import MarketSignal
from infra.logging import get_logger
from strategies.signal_types import TradeSignal


logger = get_logger(__name__)


def momentum_strategy(
    *,
    symbol: str,
    prediction: PredictionResult,
    market_signal: MarketSignal,
    research: Optional[ResearchResult],
    strategy_name: str = "crypto_momentum",
) -> TradeSignal:
    conf = float(prediction.confidence)
    exp_ret = float(prediction.expected_return)

    # Simple policy: follow predicted direction only when momentum-like indicators agree.
    macd_hist = float(market_signal.features.get("macd_hist", 0.0))
    volume_spike = float(market_signal.features.get("volume_spike", 1.0))

    wants_long = exp_ret > 0 and prediction.probability_up >= 0.5 and macd_hist > 0
    wants_short = exp_ret < 0 and prediction.probability_up <= 0.5 and macd_hist < 0

    if not (wants_long or wants_short):
        return TradeSignal.from_direction(
            symbol=symbol,
            asset_class="crypto",
            direction="hold",
            strategy=strategy_name,
            confidence=conf,
        )

    direction = "long" if wants_long else "short"
    action = "buy" if direction == "long" else "sell"

    narrative = None
    if research is not None:
        narrative = research.narrative

    risk_meta = {
        "volume_spike": volume_spike,
        "macd_hist": macd_hist,
        "expected_return": exp_ret,
        "probability_up": prediction.probability_up,
    }

    return TradeSignal.from_direction(
        symbol=symbol,
        asset_class="crypto",
        direction=direction,  # type: ignore[arg-type]
        strategy=strategy_name,
        confidence=conf,
        expected_return=exp_ret,
        narrative=narrative,
        risk=risk_meta,
    )


def mean_reversion_strategy(
    *,
    symbol: str,
    prediction: PredictionResult,
    market_signal: MarketSignal,
    research: Optional[ResearchResult],
    strategy_name: str = "crypto_mean_reversion",
) -> TradeSignal:
    conf = float(prediction.confidence)
    rsi = float(market_signal.features.get("rsi", 50.0))
    vwap_dist = float(market_signal.features.get("vwap_dist", 0.0))

    # Mean reversion triggers at extremes; confidence should come from prediction, not RSI alone.
    if prediction.confidence < 0.1:
        return TradeSignal.from_direction(
            symbol=symbol,
            asset_class="crypto",
            direction="hold",
            strategy=strategy_name,
            confidence=conf,
        )

    wants_long = rsi <= 30 and vwap_dist < 0  # below VWAP
    wants_short = rsi >= 70 and vwap_dist > 0  # above VWAP

    if not (wants_long or wants_short):
        return TradeSignal.from_direction(
            symbol=symbol,
            asset_class="crypto",
            direction="hold",
            strategy=strategy_name,
            confidence=conf,
        )

    direction = "long" if wants_long else "short"
    narrative = research.narrative if research is not None else None

    risk_meta = {"rsi": rsi, "vwap_dist": vwap_dist, "expected_return": prediction.expected_return}

    return TradeSignal.from_direction(
        symbol=symbol,
        asset_class="crypto",
        direction=direction,  # type: ignore[arg-type]
        strategy=strategy_name,
        confidence=conf,
        expected_return=float(prediction.expected_return),
        narrative=narrative,
        risk=risk_meta,
    )


def choose_best_crypto_strategy(
    *,
    symbol: str,
    prediction: PredictionResult,
    market_signal: MarketSignal,
    research: Optional[ResearchResult],
) -> TradeSignal:
    # Choose the non-hold signal with highest confidence.
    m1 = momentum_strategy(symbol=symbol, prediction=prediction, market_signal=market_signal, research=research)
    m2 = mean_reversion_strategy(
        symbol=symbol, prediction=prediction, market_signal=market_signal, research=research
    )
    if m1.direction == "hold" and m2.direction == "hold":
        return m1 if m1.confidence >= m2.confidence else m2
    if m1.direction != "hold" and m2.direction != "hold":
        return m1 if m1.confidence >= m2.confidence else m2
    return m1 if m1.direction != "hold" else m2

