from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from agents.scan_agent import MarketSignal, scan_snapshot
from data_layer.models import OHLCVBar, OHLCVSeries, NormalizedMarketSnapshot


def _make_bars(start: datetime, n: int, *, start_price: float, step: float) -> list[OHLCVBar]:
    bars: list[OHLCVBar] = []
    price = start_price
    for i in range(n):
        ts = start + timedelta(minutes=i)
        o = price
        c = price + step
        h = max(o, c) * 1.01
        l = min(o, c) * 0.99
        v = 1000 + i * 10
        bars.append(OHLCVBar(ts=ts, open=o, high=h, low=l, close=c, volume=float(v)))
        price = c
    return bars


@pytest.mark.asyncio
async def test_scan_agent_returns_signal() -> None:
    start = datetime.now(tz=timezone.utc) - timedelta(hours=10)
    bars = _make_bars(start, 180, start_price=100.0, step=0.2)
    series = OHLCVSeries(symbol="BTCUSDT", asset_class="crypto", timeframe="1h", bars=bars)

    snap = NormalizedMarketSnapshot(
        symbol="BTCUSDT",
        asset_class="crypto",
        timeframe="1h",
        ohlcv=series,
        orderbook=None,
        sentiment=[],
        macro=[],
    )

    signals = await scan_snapshot(snap)
    assert len(signals) == 1
    s = signals[0]
    assert isinstance(s, MarketSignal)
    assert s.symbol == "BTCUSDT"
    assert s.asset_class == "crypto"
    assert s.recommended_strategy in {"momentum", "mean_reversion"}

