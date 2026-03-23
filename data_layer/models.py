from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class AssetClass(str):
    CRYPTO = "crypto"
    EQUITY = "equity"


Timeframe = Literal["1m", "5m", "15m", "1h", "4h", "1d"]


class OHLCVBar(BaseModel):
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    @classmethod
    def from_timestamp(
        cls,
        ts_seconds: int | float,
        *,
        open: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> "OHLCVBar":
        return cls(
            ts=datetime.fromtimestamp(ts_seconds, tz=timezone.utc),
            open=open,
            high=high,
            low=low,
            close=close,
            volume=volume,
        )


class OHLCVSeries(BaseModel):
    symbol: str
    asset_class: str
    timeframe: Timeframe
    bars: list[OHLCVBar]


class OrderBookLevel(BaseModel):
    price: float
    size: float


class OrderBookSnapshot(BaseModel):
    symbol: str
    ts: datetime
    bids: list[OrderBookLevel]
    asks: list[OrderBookLevel]


class SentimentItem(BaseModel):
    source: str
    ts: datetime
    text: str
    sentiment_score: float  # [-1, 1] heuristic


class MacroIndicator(BaseModel):
    name: str
    ts: datetime
    value: float
    meta: dict[str, Any] = Field(default_factory=dict)


class NormalizedMarketSnapshot(BaseModel):
    symbol: str
    asset_class: str
    timeframe: Timeframe
    ohlcv: OHLCVSeries
    orderbook: Optional[OrderBookSnapshot] = None
    sentiment: list[SentimentItem] = Field(default_factory=list)
    macro: list[MacroIndicator] = Field(default_factory=list)

