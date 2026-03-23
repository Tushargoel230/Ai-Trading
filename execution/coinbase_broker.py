from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Any, Optional

import aiohttp

from execution.broker_base import Broker
from infra.logging import get_logger


logger = get_logger(__name__)


@dataclass
class CoinbaseBroker(Broker):
    api_key: str
    api_secret: str  # base64-encoded secret (Coinbase convention)
    api_passphrase: str
    base_url: str = "https://api.coinbase.com"
    session: Optional[aiohttp.ClientSession] = None
    recv_window: int = 5

    def _headers(self, *, method: str, request_path: str, body_str: str, timestamp: str) -> dict[str, str]:
        prehash = timestamp + method.upper() + request_path + (body_str or "")
        try:
            secret_bytes = base64.b64decode(self.api_secret)
        except Exception:
            # If the secret is not base64, fall back to raw bytes.
            secret_bytes = self.api_secret.encode("utf-8")

        sig = hmac.new(secret_bytes, prehash.encode("utf-8"), hashlib.sha256).digest()
        sig_b64 = base64.b64encode(sig).decode("utf-8")

        return {
            "CB-ACCESS-KEY": self.api_key,
            "CB-ACCESS-SIGN": sig_b64,
            "CB-ACCESS-TIMESTAMP": timestamp,
            "CB-ACCESS-PASSPHRASE": self.api_passphrase,
            "Content-Type": "application/json",
        }

    async def _get_session(self) -> tuple[aiohttp.ClientSession, bool]:
        if self.session is None:
            self.session = aiohttp.ClientSession()
            return self.session, True
        return self.session, False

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
        if order_type.lower() != "market":
            raise ValueError("CoinbaseBroker currently supports only market orders")

        side_u = side.upper()
        if side_u not in {"BUY", "SELL"}:
            raise ValueError("CoinbaseBroker side must be BUY or SELL semantics (use buy/sell from TradeSignal)")

        request_path = "/api/v3/brokerage/orders"
        url = self.base_url + request_path
        timestamp = str(int(time.time()))
        # Coinbase Advanced Trade uses product_id format (e.g., BTC-USD).
        # Caller is responsible for mapping our platform symbol into Coinbase product_id.
        payload: dict[str, Any] = {
            "product_id": symbol,
            "side": side_u,
            "size": str(quantity),
            "order_configuration": {"market_market_ioc": {}},
        }
        if client_order_id:
            payload["client_order_id"] = client_order_id

        body_str = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        headers = self._headers(method="POST", request_path=request_path, body_str=body_str, timestamp=timestamp)

        s, close = await self._get_session()
        try:
            async with s.post(url, data=body_str, headers=headers, timeout=20) as resp:
                resp.raise_for_status()
                return await resp.json()
        finally:
            if close:
                await self.session.close()  # type: ignore[union-attr]

    async def cancel_order(self, *, order_id: str, symbol: Optional[str] = None) -> dict[str, Any]:
        # Coinbase brokerage cancel endpoint is product/order-scoped; keep symbol optional
        # and require `symbol` for correctness in this starter.
        if not symbol:
            raise ValueError("CoinbaseBroker cancel_order requires `symbol` (product_id)")

        request_path = f"/api/v3/brokerage/orders/{order_id}"
        url = self.base_url + request_path
        timestamp = str(int(time.time()))

        headers = self._headers(method="DELETE", request_path=request_path, body_str="", timestamp=timestamp)
        s, close = await self._get_session()
        try:
            async with s.delete(url, headers=headers, timeout=20) as resp:
                resp.raise_for_status()
                return await resp.json()
        finally:
            if close:
                await self.session.close()  # type: ignore[union-attr]

    async def get_positions(self) -> dict[str, Any]:
        # Coinbase brokerage positions endpoints can be portfolio-scoped; in this starter
        # we return an empty container so the adapter remains usable for interfaces/tests.
        return {"positions": []}

    async def get_balance(self) -> dict[str, Any]:
        request_path = "/api/v3/brokerage/accounts"
        url = self.base_url + request_path
        timestamp = str(int(time.time()))
        headers = self._headers(method="GET", request_path=request_path, body_str="", timestamp=timestamp)

        s, close = await self._get_session()
        try:
            async with s.get(url, headers=headers, timeout=20) as resp:
                resp.raise_for_status()
                return await resp.json()
        finally:
            if close:
                await self.session.close()  # type: ignore[union-attr]

