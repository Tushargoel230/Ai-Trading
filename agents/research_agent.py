from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field

from agents.scan_agent import MarketSignal
from data_layer.models import MacroIndicator, NormalizedMarketSnapshot, SentimentItem
from infra.logging import get_logger


logger = get_logger(__name__)


def _extract_keywords(texts: list[str], *, max_keywords: int = 8) -> list[str]:
    stop = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "will",
        "into",
        "about",
        "has",
        "have",
        "had",
        "not",
        "but",
        "its",
        "your",
        "you",
        "they",
        "their",
        "them",
    }
    tokens: list[str] = []
    for t in texts:
        for w in re.findall(r"[a-zA-Z]{3,}", t.lower()):
            if w in stop:
                continue
            tokens.append(w)
    most = Counter(tokens).most_common(max_keywords)
    return [w for w, _ in most]


class ResearchResult(BaseModel):
    symbol: str
    sentiment_score: float  # [-1,1]
    narrative: str
    macro_summary: dict[str, Any] = Field(default_factory=dict)
    sources: list[str] = Field(default_factory=list)


async def analyze_sentiment(sentiment: list[SentimentItem]) -> float:
    if not sentiment:
        return 0.0
    vals = [s.sentiment_score for s in sentiment]
    return float(sum(vals) / len(vals))


def _build_narrative(
    symbol: str,
    market_signal: MarketSignal,
    sentiment_score: float,
    macro: list[MacroIndicator],
    sentiment_texts: list[str],
) -> str:
    keywords = _extract_keywords(sentiment_texts)
    macro_bits = [f"{m.name}={m.value:.3g}" for m in macro[:5]]

    direction_hint = "bullish" if market_signal.score >= 0 else "bearish"
    rsi = market_signal.features.get("rsi", 50.0)
    macd = market_signal.features.get("macd_hist", 0.0)

    return (
        f"{symbol} appears {direction_hint} based on scan indicators "
        f"(RSI={rsi:.1f}, MACD_hist={macd:.4f}) and aggregate sentiment (score={sentiment_score:.3f}). "
        f"Key narrative themes: {', '.join(keywords) if keywords else 'N/A'}. "
        f"Macro context: {', '.join(macro_bits) if macro_bits else 'N/A'}."
    )


@dataclass
class ResearchAgent:
    """
    Combines social/news sentiment with macro context into an LLM-ready narrative bundle.
    """

    async def run(self, *, snapshot: NormalizedMarketSnapshot, market_signal: MarketSignal) -> ResearchResult:
        sentiment_score = await analyze_sentiment(snapshot.sentiment)
        texts = [s.text for s in snapshot.sentiment[:50]]
        macro_summary = {m.name: m.value for m in snapshot.macro[:10]}
        narrative = _build_narrative(
            symbol=snapshot.symbol,
            market_signal=market_signal,
            sentiment_score=sentiment_score,
            macro=snapshot.macro,
            sentiment_texts=texts,
        )
        sources = sorted({s.source for s in snapshot.sentiment[:100]})
        return ResearchResult(
            symbol=snapshot.symbol,
            sentiment_score=sentiment_score,
            narrative=narrative,
            macro_summary=macro_summary,
            sources=sources,
        )

