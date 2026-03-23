from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

import aiohttp

from data_layer.caching import AsyncCache, cache_key, from_json_str, to_json_str
from data_layer.models import OHLCVBar, OHLCVSeries, OrderBookLevel, OrderBookSnapshot, Timeframe
from infra.logging import get_logger
from infra.retry import async_retry


logger = get_logger(__name__)


_BINANCE_INTERVAL_MAP: dict[Timeframe, str] = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}


def _ensure_utc_dt(ts_ms: int | float) -> datetime:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)


@dataclass
class CryptoDataClient:
    binance_base_url: str
    coinbase_base_url: str
    session: aiohttp.ClientSession
    cache: Optional[AsyncCache] = None

    async def close(self) -> None:
        # Intentionally not closing session by default; session lifecycle should be owned by orchestrator.
        return

    async def fetch_ohlcv(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: Timeframe,
        limit: int = 200,
    ) -> OHLCVSeries:
        """
        Fetch OHLCV from Binance or Coinbase and normalize into OHLCVSeries.
        """

        tf = _BINANCE_INTERVAL_MAP.get(timeframe, timeframe)
        normalized_symbol = symbol

        ck = cache_key("ohlcv", exchange, normalized_symbol, timeframe, limit)
        if self.cache:
            cached = await self.cache.get(ck)
            if cached is not None:
                raw = from_json_str(cached)
                return OHLCVSeries.model_validate(raw)

        if exchange == "binance":
            url = f"{self.binance_base_url}/api/v3/klines"
            params = {"symbol": normalized_symbol, "interval": tf, "limit": limit}
            bars = await self._fetch_binance_ohlcv(url=url, params=params)
        elif exchange == "coinbase":
            bars = await self._fetch_coinbase_ohlcv(
                base_url=self.coinbase_base_url,
                symbol=normalized_symbol,
                timeframe=timeframe,
                limit=limit,
            )
        else:
            raise ValueError(f"Unsupported crypto exchange: {exchange}")

        series = OHLCVSeries(symbol=normalized_symbol, asset_class="crypto", timeframe=timeframe, bars=bars)
        if self.cache:
            await self.cache.set(ck, to_json_str(series.model_dump()), ttl_seconds=60)
        return series

    @async_retry(attempts=5)
    async def _fetch_binance_ohlcv(self, *, url: str, params: dict[str, Any]) -> list[OHLCVBar]:
        async with self.session.get(url, params=params, timeout=10) as resp:
            resp.raise_for_status()
            data = await resp.json()

        bars: list[OHLCVBar] = []
        for row in data:
            # row: [ open_time, open, high, low, close, volume, ... ]
            ts_ms = int(row[0])
            bars.append(
                OHLCVBar(
                    ts=_ensure_utc_dt(ts_ms),
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    close=float(row[4]),
                    volume=float(row[5]),
                )
            )
        return bars

    async def fetch_orderbook_snapshot(
        self,
        *,
        exchange: str,
        symbol: str,
        depth: int = 100,
    ) -> OrderBookSnapshot:
        ck = cache_key("orderbook", exchange, symbol, depth)
        if self.cache:
            cached = await self.cache.get(ck)
            if cached is not None:
                raw = from_json_str(cached)
                return OrderBookSnapshot.model_validate(raw)

        if exchange == "binance":
            snapshot = await self._fetch_binance_orderbook(symbol=symbol, depth=depth)
        elif exchange == "coinbase":
            snapshot = await self._fetch_coinbase_orderbook(symbol=symbol, depth=depth)
        else:
            raise ValueError(f"Unsupported crypto exchange: {exchange}")

        if self.cache:
            await self.cache.set(ck, to_json_str(snapshot.model_dump()), ttl_seconds=15)
        return snapshot

    @async_retry(attempts=5)
    async def _fetch_binance_orderbook(self, *, symbol: str, depth: int) -> OrderBookSnapshot:
        url = f"{self.binance_base_url}/api/v3/depth"
        params = {"symbol": symbol, "limit": depth}
        async with self.session.get(url, params=params, timeout=10) as resp:
            resp.raise_for_status()
            data = await resp.json()

        ts = datetime.now(tz=timezone.utc)

        def _levels(raw: list[list[Any]]) -> list[OrderBookLevel]:
            out: list[OrderBookLevel] = []
            for price, qty in raw:
                out.append(OrderBookLevel(price=float(price), size=float(qty)))
            return out

        bids = _levels(data.get("bids", []))
        asks = _levels(data.get("asks", []))
        return OrderBookSnapshot(symbol=symbol, ts=ts, bids=bids, asks=asks)

    async def _fetch_coinbase_orderbook(self, *, symbol: str, depth: int) -> OrderBookSnapshot:
        # Coinbase pairing format is usually like BTC-USD. If caller provides BTCUSD,
        # they should configure/normalize before calling.
        url = f"{self.coinbase_base_url}/api/v3/brokerage/products/{symbol}/book"
        params = {"level": 2}

        @async_retry(attempts=5)
        async def _inner() -> dict[str, Any]:
            async with self.session.get(url, params=params, timeout=10) as resp:
                resp.raise_for_status()
                return await resp.json()

        data = await _inner()
        ts = datetime.now(tz=timezone.utc)

        bids_raw = data.get("bids", [])
        asks_raw = data.get("asks", [])

        def _levels(raw: list[dict[str, Any]]) -> list[OrderBookLevel]:
            out: list[OrderBookLevel] = []
            # Typical shape: { "price": "123.45", "size": "0.1", ... }
            for item in raw[:depth]:
                out.append(OrderBookLevel(price=float(item["price"]), size=float(item["size"])))
            return out

        bids = _levels(bids_raw)
        asks = _levels(asks_raw)
        return OrderBookSnapshot(symbol=symbol, ts=ts, bids=bids, asks=asks)

    async def _fetch_coinbase_ohlcv(
        self,
        *,
        base_url: str,
        symbol: str,
        timeframe: Timeframe,
        limit: int,
    ) -> list[OHLCVBar]:
        # Coinbase "granularity" is in seconds for /candles.
        granularity_map: dict[Timeframe, int] = {
            "1m": 60,
            "5m": 300,
            "15m": 900,
            "1h": 3600,
            "4h": 14400,
            "1d": 86400,
        }
        granularity = granularity_map[timeframe]
        url = f"{base_url}/api/v3/brokerage/products/{symbol}/candles"
        params = {"granularity": granularity, "limit": limit}

        @async_retry(attempts=5)
        async def _inner() -> list[list[Any]]:
            async with self.session.get(url, params=params, timeout=10) as resp:
                resp.raise_for_status()
                return await resp.json()

        data = await _inner()

        # Coinbase returns newest-first; normalize to oldest-first for indicator continuity.
        bars: list[OHLCVBar] = []
        for row in reversed(data):
            # row: [ time, low, high, open, close, volume ]
            ts = datetime.fromisoformat(row[0].replace("Z", "+00:00")) if isinstance(row[0], str) else datetime.now(tz=timezone.utc)
            bars.append(
                OHLCVBar(
                    ts=ts,
                    open=float(row[3]),
                    high=float(row[2]),
                    low=float(row[1]),
                    close=float(row[4]),
                    volume=float(row[5]),
                )
            )
        return bars

