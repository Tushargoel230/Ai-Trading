from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import aiohttp

from data_layer.caching import AsyncCache, cache_key, from_json_str, to_json_str
from data_layer.models import OHLCVBar, OHLCVSeries, Timeframe
from infra.logging import get_logger
from infra.retry import async_retry


logger = get_logger(__name__)


_YAHOO_INTERVAL_MAP: dict[Timeframe, str] = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "1h": "60m",
    "4h": "240m",
    "1d": "1d",
}


@dataclass
class StockDataClient:
    yahoo_base_url: str
    session: aiohttp.ClientSession
    cache: Optional[AsyncCache] = None
    polygon_base_url: str = "https://api.polygon.io"
    polygon_api_key: Optional[str] = None

    @async_retry(attempts=5)
    async def fetch_ohlcv(
        self,
        *,
        symbol: str,
        timeframe: Timeframe,
        limit: int = 200,
        range_str: str = "1mo",
    ) -> OHLCVSeries:
        interval = _YAHOO_INTERVAL_MAP[timeframe]
        ck = cache_key("ohlcv_yahoo", symbol, timeframe, limit)
        if self.cache:
            cached = await self.cache.get(ck)
            if cached is not None:
                return OHLCVSeries.model_validate(from_json_str(cached))

        url = f"{self.yahoo_base_url}/v8/finance/chart/{symbol}"
        params = {"range": range_str, "interval": interval, "includePrePost": "false"}

        async with self.session.get(url, params=params, timeout=20) as resp:
            resp.raise_for_status()
            payload = await resp.json()

        result = payload.get("chart", {}).get("result")
        if not result:
            raise ValueError(f"Yahoo returned no chart result for {symbol}")

        result0 = result[0]
        timestamps: list[int] = result0.get("timestamp", [])
        quote = (result0.get("indicators", {}).get("quote") or [{}])[0]
        opens = quote.get("open") or []
        highs = quote.get("high") or []
        lows = quote.get("low") or []
        closes = quote.get("close") or []
        volumes = quote.get("volume") or []

        bars: list[OHLCVBar] = []
        for i in range(min(len(timestamps), len(opens), len(closes), len(volumes))):
            if opens[i] is None or highs[i] is None or lows[i] is None or closes[i] is None or volumes[i] is None:
                continue
            bars.append(
                OHLCVBar(
                    ts=datetime.fromtimestamp(timestamps[i], tz=timezone.utc),
                    open=float(opens[i]),
                    high=float(highs[i]),
                    low=float(lows[i]),
                    close=float(closes[i]),
                    volume=float(volumes[i]),
                )
            )

        if limit > 0:
            bars = bars[-limit:]

        series = OHLCVSeries(symbol=symbol, asset_class="equity", timeframe=timeframe, bars=bars)
        if self.cache:
            await self.cache.set(ck, to_json_str(series.model_dump()), ttl_seconds=60)
        return series

    @async_retry(attempts=5)
    async def fetch_fundamentals(self, *, symbol: str) -> dict[str, Any]:
        """
        Fetch a small fundamentals bundle via Yahoo quoteSummary.
        """
        url = f"{self.yahoo_base_url}/v10/finance/quoteSummary/{symbol}"
        modules = "defaultKeyStatistics,assetProfile,price,summaryDetail"
        params = {"modules": modules}
        async with self.session.get(url, params=params, timeout=20) as resp:
            resp.raise_for_status()
            payload = await resp.json()

        result = payload.get("quoteSummary", {}).get("result")
        if not result:
            return {}
        return result[0]

    @async_retry(attempts=5)
    async def fetch_ohlcv_polygon(
        self,
        *,
        symbol: str,
        timeframe: Timeframe,
        limit: int = 200,
    ) -> OHLCVSeries:
        """
        Fetch OHLCV from Polygon.io aggregates endpoint and normalize.

        Note: Polygon requires API key and a date range. This method requests a window
        sized to cover `limit` bars with a small buffer.
        """
        if not self.polygon_api_key:
            raise ValueError("polygon_api_key not configured")

        # Polygon timeframe mapping.
        tf_map: dict[Timeframe, tuple[int, str]] = {
            "1m": (1, "minute"),
            "5m": (5, "minute"),
            "15m": (15, "minute"),
            "1h": (1, "hour"),
            "4h": (4, "hour"),
            "1d": (1, "day"),
        }
        mult, span = tf_map[timeframe]

        seconds_per_bar: dict[Timeframe, int] = {
            "1m": 60,
            "5m": 300,
            "15m": 900,
            "1h": 3600,
            "4h": 14400,
            "1d": 86400,
        }
        approx_seconds = seconds_per_bar[timeframe] * max(limit, 1)
        from_dt = datetime.now(tz=timezone.utc) - timedelta(seconds=approx_seconds * 2.0)
        to_dt = datetime.now(tz=timezone.utc)
        from_date = from_dt.date().isoformat()
        to_date = to_dt.date().isoformat()

        ck = cache_key("ohlcv_polygon", symbol, timeframe, limit)
        if self.cache:
            cached = await self.cache.get(ck)
            if cached is not None:
                return OHLCVSeries.model_validate(from_json_str(cached))

        url = f"{self.polygon_base_url}/v2/aggs/ticker/{symbol}/range/{mult}/{span}/{from_date}/{to_date}"
        params = {"adjusted": "true", "sort": "asc", "limit": limit, "apiKey": self.polygon_api_key}
        async with self.session.get(url, params=params, timeout=25) as resp:
            resp.raise_for_status()
            payload = await resp.json()

        results = payload.get("results") or []
        bars: list[OHLCVBar] = []
        for r in results[:limit]:
            # r has t (timestamp ms), o,h,l,c,v
            ts_ms = int(r["t"])
            bars.append(
                OHLCVBar(
                    ts=datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc),
                    open=float(r["o"]),
                    high=float(r["h"]),
                    low=float(r["l"]),
                    close=float(r["c"]),
                    volume=float(r["v"]),
                )
            )

        series = OHLCVSeries(symbol=symbol, asset_class="equity", timeframe=timeframe, bars=bars)
        if self.cache:
            await self.cache.set(ck, to_json_str(series.model_dump()), ttl_seconds=60)
        return series

