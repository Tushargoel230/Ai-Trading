from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

from infra.logging import get_logger


logger = get_logger(__name__)


@runtime_checkable
class AsyncCache(Protocol):
    async def get(self, key: str) -> Optional[str]: ...

    async def set(self, key: str, value: str, ttl_seconds: int) -> None: ...


@dataclass
class InMemoryAsyncCache:
    _store: dict[str, tuple[str, float]] = field(default_factory=dict)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def get(self, key: str) -> Optional[str]:
        async with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            value, expires_at = entry
            if expires_at < asyncio.get_running_loop().time():
                del self._store[key]
                return None
            return value

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        async with self._lock:
            expires_at = asyncio.get_running_loop().time() + ttl_seconds
            self._store[key] = (value, expires_at)


async def create_cache(*, enabled: bool, redis_url: str) -> AsyncCache:
    if not enabled:
        return InMemoryAsyncCache()

    try:
        import redis.asyncio as redis  # type: ignore
    except Exception:
        logger.warning("Redis cache requested but dependency missing; using in-memory cache")
        return InMemoryAsyncCache()

    client = redis.from_url(redis_url, decode_responses=True)

    class RedisCache:
        async def get(self, key: str) -> Optional[str]:
            return await client.get(key)

        async def set(self, key: str, value: str, ttl_seconds: int) -> None:
            await client.set(key, value, ex=ttl_seconds)

    return RedisCache()


def cache_key(*parts: Any) -> str:
    return "cache:" + ":".join(str(p) for p in parts)


def to_json_str(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def from_json_str(value: str) -> Any:
    return json.loads(value)

