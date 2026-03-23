from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from data_layer.models import NormalizedMarketSnapshot, OHLCVBar


class MarketSignal(BaseModel):
    symbol: str
    asset_class: str
    timeframe: str
    score: float
    recommended_strategy: Literal["momentum", "mean_reversion", "breakout", "earnings_drift"]
    features: dict[str, float] = Field(default_factory=dict)
    indicators: dict[str, float] = Field(default_factory=dict)


def _to_df(bars: list[OHLCVBar]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ts": b.ts,
                "open": b.open,
                "high": b.high,
                "low": b.low,
                "close": b.close,
                "volume": b.volume,
            }
            for b in bars
        ]
    ).sort_values("ts")


def rsi(series: pd.Series, period: int = 14) -> float:
    delta = series.diff()
    up = delta.clip(lower=0.0)
    down = (-delta).clip(lower=0.0)
    ma_up = up.ewm(alpha=1 / period, adjust=False).mean()
    ma_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = ma_up / (ma_down + 1e-12)
    rsi_v = 100 - (100 / (1 + rs))
    return float(rsi_v.iloc[-1])


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def macd_hist(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> float:
    fast_ema = ema(series, fast)
    slow_ema = ema(series, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return float(hist.iloc[-1])


def vwap(df: pd.DataFrame) -> float:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    cum_vol = df["volume"].cumsum()
    cum_vp = (tp * df["volume"]).cumsum()
    vwap_series = cum_vp / (cum_vol + 1e-12)
    return float(vwap_series.iloc[-1])


def rolling_volatility(df: pd.DataFrame, window: int = 20) -> float:
    returns = np.log(df["close"]).diff()
    vol = returns.rolling(window).std().iloc[-1]
    if pd.isna(vol):
        return 0.0
    return float(vol)


def volume_spike(df: pd.DataFrame, window: int = 20) -> float:
    vol = df["volume"]
    rolling_mean = vol.rolling(window).mean().iloc[-1]
    if pd.isna(rolling_mean) or rolling_mean == 0:
        return 1.0
    return float(vol.iloc[-1] / rolling_mean)


def breakout_score(df: pd.DataFrame, window: int = 20) -> float:
    highest = df["high"].rolling(window).max().iloc[-1]
    if pd.isna(highest) or highest == 0:
        return 0.0
    score = (df["close"].iloc[-1] - highest) / (highest + 1e-12)
    # score will be <=0 for highs; rescale to [-1,1] via tanh
    return float(np.tanh(5.0 * score))


def orderbook_imbalance(snapshot: NormalizedMarketSnapshot) -> float:
    if snapshot.orderbook is None:
        return 0.0
    bid_sz = sum(l.size for l in snapshot.orderbook.bids)
    ask_sz = sum(l.size for l in snapshot.orderbook.asks)
    denom = bid_sz + ask_sz
    if denom <= 0:
        return 0.0
    return float((bid_sz - ask_sz) / denom)


async def scan_snapshot(snapshot: NormalizedMarketSnapshot) -> list[MarketSignal]:
    df = _to_df(snapshot.ohlcv.bars)
    if len(df) < 30:
        return []

    last_close = float(df["close"].iloc[-1])
    last_rsi = rsi(df["close"], period=14)
    macd_h = macd_hist(df["close"])
    df_vwap = vwap(df)
    vwap_dist = float((last_close - df_vwap) / (df_vwap + 1e-12))
    vol = rolling_volatility(df, window=20)
    v_spike = volume_spike(df, window=20)
    b_score = breakout_score(df, window=20)
    ob_imb = orderbook_imbalance(snapshot)

    # Momentum vs mean-reversion tilt:
    # - momentum: RSI not at extreme, macd hist positive, vwap dist positive
    # - mean-reversion: RSI at extremes, vwap dist opposite
    momentum_bias = (macd_h > 0) * 1.0 + (vwap_dist > 0) * 0.5 + min(v_spike, 3.0) * 0.2
    reversion_bias = (last_rsi < 35) * 1.0 + (last_rsi > 65) * 1.0 + abs(vwap_dist) * 0.5

    # Build overall score. Keep it bounded for stability.
    raw = 0.6 * np.tanh(2.0 * macd_h) + 0.3 * np.tanh(2.0 * v_spike) + 0.2 * np.tanh(5.0 * vwap_dist) + 0.1 * ob_imb
    raw += 0.15 * np.tanh(10.0 * (50.0 - abs(last_rsi - 50.0)))  # reward mid-range RSI
    score = float(np.tanh(raw))

    if snapshot.asset_class == "crypto":
        recommended = "momentum" if momentum_bias >= reversion_bias else "mean_reversion"
    else:
        # Equity: use breakout when breakout_score magnitude is strong.
        recommended = "breakout" if abs(b_score) > 0.25 else "earnings_drift"

    indicators = {
        "rsi": last_rsi,
        "macd_hist": macd_h,
        "vwap": df_vwap,
        "vwap_dist": vwap_dist,
        "volatility": vol,
        "volume_spike": v_spike,
        "breakout_score": b_score,
        "orderbook_imbalance": ob_imb,
    }

    features = {
        "rsi": last_rsi,
        "macd_hist": macd_h,
        "vwap_dist": vwap_dist,
        "volatility": vol,
        "volume_spike": v_spike,
        "breakout_score": b_score,
        "orderbook_imbalance": ob_imb,
    }

    # Score can be used to rank opportunities; include sign to guide direction.
    return [
        MarketSignal(
            symbol=snapshot.symbol,
            asset_class=snapshot.asset_class,
            timeframe=snapshot.timeframe,
            score=score,
            recommended_strategy=recommended,  # type: ignore[arg-type]
            features=features,
            indicators=indicators,
        )
    ]

