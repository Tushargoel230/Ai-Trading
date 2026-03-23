from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import aiohttp

from execution.broker_base import Broker
from infra.logging import get_logger


logger = get_logger(__name__)


@dataclass
class AlpacaBroker(Broker):
    api_key: str
    api_secret: str
    base_url: str = "https://paper-api.alpaca.markets"
    session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> tuple[aiohttp.ClientSession, bool]:
        if self.session is None:
            self.session = aiohttp.ClientSession()
            return self.session, True
        return self.session, False

    def _headers(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.api_secret,
            "Content-Type": "application/json",
        }

    async def place_order(
        self,
        *,
        symbol: str,
        side: str,
        quantity: float,
        order_type: str = "market",
        time_in_force: str = "day",
        client_order_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        s, close = await self._get_session()
        try:
            url = f"{self.base_url}/v2/orders"
            payload: dict[str, Any] = {
                "symbol": symbol,
                "side": side,
                "qty": quantity,
                "type": order_type,
                "time_in_force": time_in_force,
            }
            if client_order_id:
                payload["client_order_id"] = client_order_id
            if metadata:
                payload["order_class"] = metadata.get("order_class", "simple")

            async with s.post(url, json=payload, headers=self._headers(), timeout=20) as resp:
                resp.raise_for_status()
                return await resp.json()
        finally:
            if close:
                await self.session.close()  # type: ignore[union-attr]

    async def cancel_order(self, *, order_id: str, symbol: Optional[str] = None) -> dict[str, Any]:
        s, close = await self._get_session()
        try:
            url = f"{self.base_url}/v2/orders/{order_id}"
            async with s.delete(url, headers=self._headers(), timeout=20) as resp:
                resp.raise_for_status()
                return await resp.json()
        finally:
            if close:
                await self.session.close()  # type: ignore[union-attr]

    async def get_positions(self) -> dict[str, Any]:
        s, close = await self._get_session()
        try:
            url = f"{self.base_url}/v2/positions"
            async with s.get(url, headers=self._headers(), timeout=20) as resp:
                resp.raise_for_status()
                return await resp.json()
        finally:
            if close:
                await self.session.close()  # type: ignore[union-attr]

    async def get_balance(self) -> dict[str, Any]:
        s, close = await self._get_session()
        try:
            url = f"{self.base_url}/v2/account"
            async with s.get(url, headers=self._headers(), timeout=20) as resp:
                resp.raise_for_status()
                return await resp.json()
        finally:
            if close:
                await self.session.close()  # type: ignore[union-attr]

