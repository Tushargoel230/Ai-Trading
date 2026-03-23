from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field

from agents.prediction_agent import PredictionResult
from infra.logging import get_logger
from infra.metrics import Metrics
from infra.config_loader import RiskSettings, Settings
from strategies.signal_types import TradeSignal


logger = get_logger(__name__)


class PortfolioState(BaseModel):
    current_drawdown_fraction: float = 0.0
    portfolio_value: float = 1.0
    current_position_fractions: dict[str, float] = Field(default_factory=dict)
    correlation_by_symbol_pair: dict[str, float] = Field(default_factory=dict)  # key "A|B" -> corr


class RiskAssessment(BaseModel):
    symbol: str
    strategy: str
    direction: str
    position_fraction: float  # fraction of portfolio value
    max_position_fraction: float
    max_portfolio_fraction: float
    risk_off: bool
    risk_flags: list[str] = Field(default_factory=list)
    correlation_ok: bool = True


def fractional_kelly_position_fraction(
    *,
    probability_up: float,
    expected_return: float,
    volatility: float,
    max_position_fraction: float,
) -> float:
    """
    Fractional Kelly-inspired sizing:
    - Interpret probability_up as probability of a positive outcome.
    - Use expected_return/volatility as an approximate signal-to-noise.
    """
    p = float(np.clip(probability_up, 1e-6, 1 - 1e-6))
    # Edge proxy
    edge = (p - 0.5) * float(np.tanh(expected_return * 20.0))
    denom = float(max(volatility, 1e-6))
    raw = edge / denom
    # Convert into a small sizing fraction; clamp.
    frac = 0.15 * raw
    return float(np.clip(frac, 0.0, max_position_fraction))


@dataclass
class RiskAgent:
    settings: Settings

    def assess(
        self,
        *,
        trade_signal: TradeSignal,
        prediction: PredictionResult,
        portfolio: PortfolioState,
        metrics: Optional[Metrics] = None,
    ) -> RiskAssessment:
        rs = self.settings.risk

        max_pos_frac = float(rs.max_position_fraction)
        max_port_frac = float(rs.max_portfolio_fraction)

        risk_flags: list[str] = []
        risk_off = False

        if trade_signal.direction == "hold":
            return RiskAssessment(
                symbol=trade_signal.symbol,
                strategy=trade_signal.strategy,
                direction=trade_signal.direction,
                position_fraction=0.0,
                max_position_fraction=max_pos_frac,
                max_portfolio_fraction=max_port_frac,
                risk_off=True,
                risk_flags=["hold"],
            )

        if portfolio.current_drawdown_fraction >= rs.drawdown_stop_fraction:
            risk_off = True
            risk_flags.append("drawdown_stop")

        if prediction.confidence < rs.min_confidence:
            # In practice confidence gating reduces variance in the Kelly sizing.
            risk_off = True
            risk_flags.append("low_confidence")

        volatility = float(trade_signal.risk.get("volatility", prediction.features.get("volatility", 0.0)))
        vol = float(abs(volatility)) if volatility != 0.0 else 0.2

        base_fraction = fractional_kelly_position_fraction(
            probability_up=prediction.probability_up,
            expected_return=prediction.expected_return,
            volatility=vol,
            max_position_fraction=max_pos_frac,
        )

        position_fraction = base_fraction

        # Correlation check: if the new position is strongly correlated with existing exposure, reduce size.
        correlation_ok = True
        if portfolio.current_position_fractions:
            for existing_symbol, existing_frac in portfolio.current_position_fractions.items():
                if existing_symbol == trade_signal.symbol or existing_frac <= 0:
                    continue
                key = f"{existing_symbol}|{trade_signal.symbol}"
                corr = float(portfolio.correlation_by_symbol_pair.get(key, 0.0))
                if abs(corr) >= 0.75 and existing_frac + position_fraction > 0.1:
                    correlation_ok = False
                    position_fraction *= 0.5
                    risk_flags.append(f"corr_reduce:{existing_symbol}:{corr:.2f}")

        # Max portfolio fraction cap
        current_port_frac = sum(portfolio.current_position_fractions.values())
        if current_port_frac + position_fraction > max_port_frac:
            if max_port_frac <= current_port_frac:
                position_fraction = 0.0
                risk_flags.append("portfolio_cap_reached")
            else:
                position_fraction = max_port_frac - current_port_frac
                risk_flags.append("portfolio_cap_scaled")

        if risk_off:
            position_fraction = 0.0

        if metrics is not None:
            metrics.incr("risk_assessments_total")
            metrics.set_gauge("risk_position_fraction", position_fraction)

        return RiskAssessment(
            symbol=trade_signal.symbol,
            strategy=trade_signal.strategy,
            direction=trade_signal.direction,
            position_fraction=float(position_fraction),
            max_position_fraction=max_pos_frac,
            max_portfolio_fraction=max_port_frac,
            risk_off=risk_off,
            risk_flags=risk_flags,
            correlation_ok=correlation_ok,
        )

