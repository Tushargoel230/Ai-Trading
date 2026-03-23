from __future__ import annotations

import hmac
import hashlib
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any, Optional

import aiohttp

from execution.broker_base import Broker
from infra.logging import get_logger


logger = get_logger(__name__)


@dataclass
class BinanceBroker(Broker):
    api_key: str
    api_secret: str
    base_url: str = "https://api.binance.com"
    session: Optional[aiohttp.ClientSession] = None
    recv_window: int = 5000

    async def _get_session(self) -> tuple[aiohttp.ClientSession, bool]:
        if self.session is None:
            self.session = aiohttp.ClientSession()
            return self.session, True
        return self.session, False

    def _headers(self) -> dict[str, str]:
        return {"X-MBX-APIKEY": self.api_key}

    def _sign_params(self, params: dict[str, Any]) -> str:
        query_string = urllib.parse.urlencode(params, doseq=True)
        signature = hmac.new(self.api_secret.encode("utf-8"), query_string.encode("utf-8"), hashlib.sha256).hexdigest()
        return signature

    def _to_buy_sell(self, side: str) -> str:
        s = side.lower()
        if s in {"buy", "long"}:
            return "BUY"
        if s in {"sell", "short"}:
            return "SELL"
        raise ValueError(f"Unsupported side for Binance broker: {side}")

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
            url = f"{self.base_url}/api/v3/order"
            side_b = self._to_buy_sell(side)
            ts = int(time.time() * 1000)
            params: dict[str, Any] = {
                "symbol": symbol,
                "side": side_b,
                "type": order_type.upper(),
                "quantity": quantity,
                "timestamp": ts,
                "recvWindow": self.recv_window,
            }
            if client_order_id:
                params["newClientOrderId"] = client_order_id
            if metadata and "price" in metadata:
                params["price"] = metadata["price"]

            params["signature"] = self._sign_params(params)

            async with s.post(url, params=params, headers=self._headers(), timeout=20) as resp:
                resp.raise_for_status()
                return await resp.json()
        finally:
            if close:
                await self.session.close()  # type: ignore[union-attr]

    async def cancel_order(self, *, order_id: str, symbol: Optional[str] = None) -> dict[str, Any]:
        s, close = await self._get_session()
        try:
            if not symbol:
                raise ValueError("Binance cancel_order requires `symbol`")

            url = f"{self.base_url}/api/v3/order"
            ts = int(time.time() * 1000)
            params: dict[str, Any] = {
                "symbol": symbol,
                "orderId": order_id,
                "timestamp": ts,
                "recvWindow": self.recv_window,
            }
            params["signature"] = self._sign_params(params)

            async with s.delete(url, params=params, headers=self._headers(), timeout=20) as resp:
                resp.raise_for_status()
                return await resp.json()
        finally:
            if close:
                await self.session.close()  # type: ignore[union-attr]

    async def get_positions(self) -> dict[str, Any]:
        return {"balances": (await self.get_balance()).get("balances", [])}

    async def get_balance(self) -> dict[str, Any]:
        s, close = await self._get_session()
        try:
            url = f"{self.base_url}/api/v3/account"
            ts = int(time.time() * 1000)
            params = {"timestamp": ts, "recvWindow": self.recv_window}
            params["signature"] = self._sign_params(params)
            async with s.get(url, params=params, headers=self._headers(), timeout=20) as resp:
                resp.raise_for_status()
                return await resp.json()
        finally:
            if close:
                await self.session.close()  # type: ignore[union-attr]

