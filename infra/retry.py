from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Optional, TypeVar

from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

T = TypeVar("T")


def async_retry(
    *,
    attempts: int = 5,
    min_wait_seconds: float = 0.5,
    max_wait_seconds: float = 10.0,
    retry_predicate: Optional[Any] = None,
) -> Callable[[Callable[..., Awaitable[T]]], Callable[..., Awaitable[T]]]:
    """
    Decorator for retrying async functions with exponential backoff.
    """

    import asyncio

    if retry_predicate is None:
        # Avoid referencing asyncio in a top-level import (helps type checkers).
        import aiohttp

        retry_predicate = retry_if_exception_type(
            (
                aiohttp.ClientError,
                aiohttp.ClientResponseError,
                asyncio.TimeoutError,
            )
        )

    def decorator(fn: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        return retry(
            stop=stop_after_attempt(attempts),
            wait=wait_exponential_jitter(initial=min_wait_seconds, max=max_wait_seconds),
            retry=retry_predicate,
            reraise=True,
        )(fn)

    return decorator

