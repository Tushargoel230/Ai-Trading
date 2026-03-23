from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import aiohttp

from data_layer.caching import AsyncCache, cache_key, from_json_str, to_json_str
from data_layer.models import MacroIndicator
from infra.logging import get_logger
from infra.retry import async_retry


logger = get_logger(__name__)


@dataclass
class MacroDataClient:
    session: aiohttp.ClientSession
    cache: Optional[AsyncCache] = None

    @staticmethod
    def _utc_from_fred_date(s: str) -> datetime:
        # FRED CSV uses YYYY-MM-DD
        dt = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return dt

    @async_retry(attempts=5)
    async def fetch_fred_series(self, *, series_id: str) -> list[MacroIndicator]:
        ck = cache_key("fred", series_id)
        if self.cache:
            cached = await self.cache.get(ck)
            if cached is not None:
                raw = from_json_str(cached)
                return [MacroIndicator.model_validate(x) for x in raw]

        # FRED graph endpoint works without API key in many cases.
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        async with self.session.get(url, timeout=20) as resp:
            resp.raise_for_status()
            csv_text = await resp.text()

        buf = io.StringIO(csv_text)
        reader = csv.DictReader(buf)
        out: list[MacroIndicator] = []
        for row in reader:
            date_s = row.get("DATE")
            val_s = row.get(series_id)
            if not date_s or not val_s:
                continue
            try:
                v = float(val_s)
            except ValueError:
                continue
            out.append(
                MacroIndicator(
                    name=series_id,
                    ts=self._utc_from_fred_date(date_s),
                    value=v,
                )
            )

        if self.cache:
            await self.cache.set(ck, to_json_str([x.model_dump() for x in out]), ttl_seconds=3600)
        return out

