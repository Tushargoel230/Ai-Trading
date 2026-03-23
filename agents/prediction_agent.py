from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field

from agents.research_agent import ResearchResult
from agents.scan_agent import MarketSignal
from data_layer.models import NormalizedMarketSnapshot
from infra.logging import get_logger
from models.feature_engineering import build_feature_vector
from models.inference import ModelManager


logger = get_logger(__name__)


class PredictionResult(BaseModel):
    symbol: str
    probability_up: float  # [0,1]
    expected_return: float
    confidence: float  # [0,1]
    model_used: str = "heuristic"
    features: dict[str, float] = Field(default_factory=dict)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + float(np.exp(-x)))


@dataclass
class PredictionAgent:
    model_manager: Optional[ModelManager] = None

    def _heuristic_predict(self, snapshot: NormalizedMarketSnapshot, market_signal: MarketSignal) -> tuple[float, float, float]:
        last_close = float(snapshot.ohlcv.bars[-1].close)
        vwap_dist = float(market_signal.features.get("vwap_dist", 0.0))
        macd_h = float(market_signal.features.get("macd_hist", 0.0))
        rsi_v = float(market_signal.features.get("rsi", 50.0))
        vol = float(market_signal.features.get("volatility", 0.0))

        z = 3.0 * vwap_dist + 1.5 * np.tanh(macd_h) + 0.02 * (rsi_v - 50.0) - 1.0 * min(vol, 2.0)
        p_up = _sigmoid(z)
        exp_ret = 0.01 * (vwap_dist + 0.5 * np.tanh(macd_h)) - 0.005 * vol
        confidence = float(min(1.0, max(0.0, abs(p_up - 0.5) * 2.0)))
        return p_up, float(exp_ret), confidence

    async def run(
        self,
        *,
        snapshot: NormalizedMarketSnapshot,
        market_signal: MarketSignal,
        research: Optional[ResearchResult],
    ) -> PredictionResult:
        feature_vec, features = build_feature_vector(snapshot=snapshot, market_signal=market_signal, research=research)

        mm = self.model_manager
        if mm is None or (getattr(mm, "classifier", None) is None and getattr(mm, "regressor", None) is None):
            # If no model is provided, use heuristic.
            p_up, exp_ret, conf = self._heuristic_predict(snapshot, market_signal)
            return PredictionResult(
                symbol=snapshot.symbol,
                probability_up=p_up,
                expected_return=exp_ret,
                confidence=conf,
                model_used="heuristic",
                features=features,
            )

        try:
            p_up, exp_ret = mm.predict(feature_vec)
            conf = float(min(1.0, max(0.0, abs(p_up - 0.5) * 2.0)))
            return PredictionResult(
                symbol=snapshot.symbol,
                probability_up=float(p_up),
                expected_return=float(exp_ret),
                confidence=conf,
                model_used="xgboost",
                features=features,
            )
        except FileNotFoundError:
            logger.warning("Model files missing; falling back to heuristic")
            p_up, exp_ret, conf = self._heuristic_predict(snapshot, market_signal)
            return PredictionResult(
                symbol=snapshot.symbol,
                probability_up=p_up,
                expected_return=exp_ret,
                confidence=conf,
                model_used="heuristic",
                features=features,
            )

