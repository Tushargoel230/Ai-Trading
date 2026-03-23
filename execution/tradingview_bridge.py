from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import aiohttp

from strategies.signal_types import TradeSignal
from infra.logging import get_logger


logger = get_logger(__name__)


@dataclass
class TradingViewBridge:
    webhook_url: str
    timeout_seconds: float = 10.0
    session: Optional[aiohttp.ClientSession] = None

    async def send_webhook(self, *, signal: TradeSignal) -> None:
        payload: dict[str, Any] = {
            "symbol": signal.symbol,
            "action": signal.action,
            "confidence": float(signal.confidence),
            "strategy": signal.strategy,
        }

        close_session = False
        if self.session is None:
            self.session = aiohttp.ClientSession()
            close_session = True

        try:
            async with self.session.post(self.webhook_url, json=payload, timeout=self.timeout_seconds) as resp:
                # TradingView might respond 2xx quickly; treat other codes as errors.
                if resp.status >= 400:
                    text = await resp.text()
                    logger.error("TradingView webhook failed", extra={"extra": {"status": resp.status, "body": text}})
                    resp.raise_for_status()
        finally:
            if close_session and self.session is not None:
                await self.session.close()

