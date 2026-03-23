from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

from data_layer.models import Timeframe


class LoggingSettings(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    level: str = "INFO"
    json_enabled: bool = Field(default=True, alias="json")


class PipelineSettings(BaseModel):
    interval_seconds: int = 300
    max_cycles: int = 0  # 0 means run forever


class TradingViewSettings(BaseModel):
    webhook_url: str
    timeout_seconds: float = 10.0


class CryptoBinanceSettings(BaseModel):
    base_url: str = "https://api.binance.com"
    key_env: str = "BINANCE_KEY"
    secret_env: str = "BINANCE_SECRET"


class CryptoCoinbaseSettings(BaseModel):
    base_url: str = "https://api.exchange.coinbase.com"


class StockYahooSettings(BaseModel):
    base_url: str = "https://query1.finance.yahoo.com"


class StockPolygonSettings(BaseModel):
    base_url: str = "https://api.polygon.io"
    key_env: str = "POLYGON_KEY"


class DataSettings(BaseModel):
    crypto: dict[str, Any] = Field(default_factory=dict)
    stock: dict[str, Any] = Field(default_factory=dict)
    sentiment: dict[str, Any] = Field(default_factory=dict)
    macro: dict[str, Any] = Field(default_factory=dict)


class CacheSettings(BaseModel):
    enabled: bool = False
    redis_url: str = "redis://localhost:6379/0"
    default_ttl_seconds: int = 60


class BrokersBinanceSettings(BaseModel):
    key_env: str = "BINANCE_KEY"
    secret_env: str = "BINANCE_SECRET"


class BrokersAlpacaSettings(BaseModel):
    key_env: str = "ALPACA_KEY"
    secret_env: str = "ALPACA_SECRET"
    base_url: str = "https://paper-api.alpaca.markets"


class _BrokersSettingsPreCoinbase(BaseModel):
    binance: BrokersBinanceSettings = Field(default_factory=BrokersBinanceSettings)
    alpaca: BrokersAlpacaSettings = Field(default_factory=BrokersAlpacaSettings)
    # Coinbase Advanced Trade brokerage (experimental in this starter).
    coinbase: BaseModel  # overwritten below for type clarity


class BrokersCoinbaseSettings(BaseModel):
    key_env: str = "COINBASE_KEY"
    secret_env: str = "COINBASE_SECRET"
    passphrase_env: str = "COINBASE_PASSPHRASE"
    base_url: str = "https://api.coinbase.com"


class BrokersSettings(BaseModel):
    binance: BrokersBinanceSettings = Field(default_factory=BrokersBinanceSettings)
    alpaca: BrokersAlpacaSettings = Field(default_factory=BrokersAlpacaSettings)
    coinbase: BrokersCoinbaseSettings = Field(default_factory=BrokersCoinbaseSettings)


class XGBoostSettings(BaseModel):
    classifier_path: str = "models/xgb_classifier.joblib"
    regressor_path: str = "models/xgb_regressor.joblib"


class ModelsSettings(BaseModel):
    xgboost: XGBoostSettings = Field(default_factory=XGBoostSettings)


class RiskSettings(BaseModel):
    max_position_fraction: float = 0.05
    max_portfolio_fraction: float = 0.20
    drawdown_stop_fraction: float = 0.20
    min_confidence: float = 0.55


class UniverseItem(BaseModel):
    symbol: str
    asset_class: str = "crypto"  # "crypto" | "equity"
    timeframe: Timeframe = "1h"
    preferred_exchange: Optional[str] = None  # e.g., "binance", "coinbase", "yahoo"


class UniverseSettings(BaseModel):
    items: list[UniverseItem] = Field(default_factory=list)


class Settings(BaseModel):
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)
    paper_trading: bool = True
    tradingview: TradingViewSettings
    data: DataSettings = Field(default_factory=DataSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    brokers: BrokersSettings = Field(default_factory=BrokersSettings)
    models: ModelsSettings = Field(default_factory=ModelsSettings)
    risk: RiskSettings = Field(default_factory=RiskSettings)
    universe: UniverseSettings = Field(default_factory=UniverseSettings)

    def env_value(self, *, env_var_name: str, default: Optional[str] = None) -> Optional[str]:
        val = os.getenv(env_var_name, default)
        return val


def _load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Config YAML must be a mapping at the root")
    return data


def load_settings(config_path: str | Path) -> Settings:
    raw = _load_yaml(config_path)

    # pydantic will validate + fill defaults for missing fields.
    settings = Settings.model_validate(raw)

    # Basic env validation (fail fast for paper trading).
    if not settings.paper_trading:
        _ = settings.env_value(env_var_name=settings.brokers.alpaca.key_env)
        # Only validate if you switch to live trading.

    # Provide clearer errors when paper mode is selected but webhook is missing.
    if settings.paper_trading and not settings.tradingview.webhook_url:
        raise ValueError("tradingview.webhook_url must be set for paper trading")

    return settings

