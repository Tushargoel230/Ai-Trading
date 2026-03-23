from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import quote

import aiohttp
from xml.etree import ElementTree as ET

from data_layer.caching import AsyncCache, cache_key, from_json_str, to_json_str
from data_layer.models import SentimentItem
from infra.logging import get_logger
from infra.retry import async_retry


logger = get_logger(__name__)


_POS_WORDS = {
    "beat",
    "upgrade",
    "surge",
    "strong",
    "growth",
    "bull",
    "record",
    "profit",
    "win",
    "positive",
    "exceed",
}

_NEG_WORDS = {
    "miss",
    "downgrade",
    "plunge",
    "weak",
    "decline",
    "bear",
    "lawsuit",
    "loss",
    "negative",
    "lawsuit",
    "risk",
    "drop",
}


def heuristic_sentiment_score(text: str) -> float:
    t = text.lower()
    pos = sum(1 for w in _POS_WORDS if w in t)
    neg = sum(1 for w in _NEG_WORDS if w in t)
    total = pos + neg
    if total == 0:
        return 0.0
    score = (pos - neg) / total
    return max(-1.0, min(1.0, float(score)))


@dataclass
class SentimentDataClient:
    session: aiohttp.ClientSession
    cache: Optional[AsyncCache] = None

    @staticmethod
    def _utc_now() -> datetime:
        return datetime.now(tz=timezone.utc)

    @async_retry(attempts=5)
    async def fetch_rss(self, *, feed_url: str, max_items: int = 20) -> list[SentimentItem]:
        ck = cache_key("rss", feed_url, max_items)
        if self.cache:
            cached = await self.cache.get(ck)
            if cached is not None:
                raw = from_json_str(cached)
                return [SentimentItem.model_validate(x) for x in raw]

        async with self.session.get(feed_url, timeout=20) as resp:
            resp.raise_for_status()
            xml_text = await resp.text()

        root = ET.fromstring(xml_text)
        # RSS 2.0: channel/item
        items = root.findall(".//channel/item")
        out: list[SentimentItem] = []
        for item in items[:max_items]:
            title = (item.findtext("title") or "").strip()
            desc = (item.findtext("description") or "").strip()
            text = f"{title}. {desc}".strip()
            if not text:
                continue
            out.append(
                SentimentItem(
                    source="rss",
                    ts=self._utc_now(),
                    text=text,
                    sentiment_score=heuristic_sentiment_score(text),
                )
            )

        if self.cache:
            await self.cache.set(ck, to_json_str([x.model_dump() for x in out]), ttl_seconds=120)
        return out

    @async_retry(attempts=5)
    async def fetch_reddit_search(self, *, query: str, limit: int = 20) -> list[SentimentItem]:
        """
        Unauthenticated Reddit endpoint (public JSON) for basic sentiment ingestion.
        """
        ck = cache_key("reddit_search", query, limit)
        if self.cache:
            cached = await self.cache.get(ck)
            if cached is not None:
                raw = from_json_str(cached)
                return [SentimentItem.model_validate(x) for x in raw]

        url = f"https://www.reddit.com/search.json?q={quote(query)}&sort=new&limit={limit}"
        headers = {"User-Agent": "ai-trading-firm/0.1"}
        async with self.session.get(url, headers=headers, timeout=20) as resp:
            resp.raise_for_status()
            payload = await resp.json()

        posts = (payload.get("data", {}).get("children") or [])[:limit]
        out: list[SentimentItem] = []
        for p in posts:
            d = p.get("data") or {}
            title = (d.get("title") or "").strip()
            selftext = (d.get("selftext") or "").strip()
            text = f"{title}. {selftext}".strip()
            if not text:
                continue
            out.append(
                SentimentItem(
                    source="reddit",
                    ts=self._utc_now(),
                    text=text,
                    sentiment_score=heuristic_sentiment_score(text),
                )
            )

        if self.cache:
            await self.cache.set(ck, to_json_str([x.model_dump() for x in out]), ttl_seconds=120)
        return out

    async def fetch_twitter_mock(self, *, query: str, limit: int = 20) -> list[SentimentItem]:
        """
        Twitter/X requires auth for production usage; this returns an empty list unless
        you integrate a provider upstream.
        """
        logger.info("Twitter mock: no auth configured", extra={"extra": {"query": query, "limit": limit}})
        return []

