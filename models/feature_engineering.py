from __future__ import annotations

from typing import Optional

import numpy as np

from agents.research_agent import ResearchResult
from agents.scan_agent import MarketSignal
from data_layer.models import NormalizedMarketSnapshot


def build_feature_vector(
    *,
    snapshot: NormalizedMarketSnapshot,
    market_signal: MarketSignal,
    research: Optional[ResearchResult],
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Produce a stable numeric feature vector from normalized market data + agent outputs.

    NOTE: This feature ordering must match your XGBoost training script.
    """
    feats: dict[str, float] = {}

    # Scan/technical features
    feats["rsi"] = float(market_signal.features.get("rsi", 50.0))
    feats["macd_hist"] = float(market_signal.features.get("macd_hist", 0.0))
    feats["vwap_dist"] = float(market_signal.features.get("vwap_dist", 0.0))
    feats["volatility"] = float(market_signal.features.get("volatility", 0.0))
    feats["volume_spike"] = float(market_signal.features.get("volume_spike", 1.0))
    feats["breakout_score"] = float(market_signal.features.get("breakout_score", 0.0))
    feats["orderbook_imbalance"] = float(market_signal.features.get("orderbook_imbalance", 0.0))

    # Sentiment
    if research is not None:
        feats["sentiment_score"] = float(research.sentiment_score)
    else:
        sentiment_vals = [s.sentiment_score for s in snapshot.sentiment[-20:]]
        feats["sentiment_score"] = float(np.mean(sentiment_vals)) if sentiment_vals else 0.0

    # Macro context (fixed-size bundle: first 5 indicators)
    macro_vals = [float(m.value) for m in snapshot.macro[:5]]
    while len(macro_vals) < 5:
        macro_vals.append(0.0)
    for i, v in enumerate(macro_vals):
        feats[f"macro_{i}"] = float(v)

    order = [
        "rsi",
        "macd_hist",
        "vwap_dist",
        "volatility",
        "volume_spike",
        "breakout_score",
        "orderbook_imbalance",
        "sentiment_score",
        "macro_0",
        "macro_1",
        "macro_2",
        "macro_3",
        "macro_4",
    ]

    x = np.array([feats[k] for k in order], dtype=float).reshape(1, -1)
    return x, feats

