from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


OrderStatus = Literal["submitted", "filled", "rejected", "cancelled", "paper_submitted"]


class TradeOutcome(BaseModel):
    symbol: str
    asset_class: str
    strategy: str
    direction: Literal["long", "short"]
    action: Literal["buy", "sell"]
    quantity: float
    entry_price: Optional[float] = None
    exit_price: Optional[float] = None
    pnl: Optional[float] = None
    probability_up: Optional[float] = None
    expected_return: Optional[float] = None
    confidence: Optional[float] = None
    risk_flags: list[str] = Field(default_factory=list)
    status: OrderStatus = "submitted"
    broker_order_id: Optional[str] = None
    failure_reason: Optional[str] = None
    ts: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))


class OrderTracker:
    """
    Minimal in-memory order tracking.
    Extend with persistence (DB/Redis) for production-grade recovery.
    """

    def __init__(self) -> None:
        self._by_broker_id: dict[str, TradeOutcome] = {}

    def upsert(self, outcome: TradeOutcome) -> None:
        if outcome.broker_order_id:
            self._by_broker_id[str(outcome.broker_order_id)] = outcome

    def get(self, broker_order_id: str) -> Optional[TradeOutcome]:
        return self._by_broker_id.get(broker_order_id)


