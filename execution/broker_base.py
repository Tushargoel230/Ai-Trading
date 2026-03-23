from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class Broker(ABC):
    @abstractmethod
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
        raise NotImplementedError

    @abstractmethod
    async def cancel_order(self, *, order_id: str, symbol: Optional[str] = None) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    async def get_positions(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    async def get_balance(self) -> dict[str, Any]:
        raise NotImplementedError

