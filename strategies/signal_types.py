from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


Direction = Literal["long", "short", "hold"]


class TradeSignal(BaseModel):
    symbol: str
    asset_class: str
    direction: Direction
    action: Literal["buy", "sell", "hold"]
    strategy: str
    confidence: float
    expected_return: Optional[float] = None
    narrative: Optional[str] = None
    risk: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_direction(
        cls,
        *,
        symbol: str,
        asset_class: str,
        direction: Direction,
        strategy: str,
        confidence: float,
        expected_return: Optional[float] = None,
        narrative: Optional[str] = None,
        risk: Optional[dict[str, Any]] = None,
    ) -> "TradeSignal":
        if direction == "long":
            action: Literal["buy"] = "buy"
        elif direction == "short":
            action = "sell"
        else:
            action = "hold"
        return cls(
            symbol=symbol,
            asset_class=asset_class,
            direction=direction,
            action=action,
            strategy=strategy,
            confidence=confidence,
            expected_return=expected_return,
            narrative=narrative,
            risk=risk or {},
        )

