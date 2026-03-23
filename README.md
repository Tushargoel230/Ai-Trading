## AI Trading Firm (Production-Grade Starter)

This repository is a modular, async-first algorithmic trading platform skeleton designed to be extended into a production system.

### Features

- Crypto trading: Binance + Coinbase
- Stock trading: Alpaca execution adapter + Yahoo Finance data ingestion
- Paper trading: TradingView webhooks
- Live trading: broker adapters (paper vs live is config-driven)
- Async data fetching, retries, and optional caching
- Agent-driven pipeline: scan -> research -> predict -> risk -> execute -> postmortem
- XGBoost training + inference scaffolding

### Requirements

- Python 3.11+

### Setup

```bash
cd ai_trading_firm
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Configure
Edit `config/config.yaml` and/or set environment variables (API keys, webhook URL, etc).

Optional data APIs:
- Polygon OHLCV: set `POLYGON_KEY` (and `data.stock.polygon` in `config/config.yaml`).

### Run (paper trading)

```bash
python main.py --config config/config.yaml
```

Set `paper_trading: true` in the config to route orders to TradingView webhooks.

Run unit tests:

```bash
pytest -q
```

Train models (optional):

```bash
python models/train_xgboost.py --csv path/to/dataset.csv
```

### Switch to live trading

Set `paper_trading: false` and provide broker credentials via environment variables:

- `ALPACA_KEY` / `ALPACA_SECRET` (for equities)
- `BINANCE_KEY` / `BINANCE_SECRET` (for crypto)
- Optional Coinbase live adapter:
  - `COINBASE_KEY` / `COINBASE_SECRET` / `COINBASE_PASSPHRASE` (for crypto)
  - Note: Coinbase expects `product_id` format (e.g. `BTC-USD`). In this starter, `UniverseItem.symbol` is passed through directly to the broker, so set symbols accordingly for Coinbase.

Then run:

```bash
python main.py --config config/config.yaml
```

### TradingView webhook setup (paper mode)

In paper mode, this system sends a JSON POST to `tradingview.webhook_url` (configured in `config/config.yaml`).

The payload format is:

```json
{
  "symbol": "BTCUSDT",
  "action": "buy",
  "confidence": 0.73,
  "strategy": "crypto_momentum"
}
```

TradingView itself does not provide a native way for external services to directly "push" HTTP requests into a Pine strategy. In practice, `tradingview.webhook_url` should be a webhook receiver/bridge you run (or a broker connector that understands this JSON) that converts the payload into TradingView paper orders.

For example, the included Pine script `pine/paper_webhook_strategy.pine` demonstrates how a strategy can parse the same JSON fields and place paper trades, controlled by the `PAPER_TRADING` toggle.

1. Add `pine/paper_webhook_strategy.pine` to a chart.
2. Set `PAPER_TRADING = true`.
3. Provide the incoming JSON payload via the script input `Incoming webhook JSON` (or via your adapter/bridge, if you implement one).

### Risk Disclaimer

This software is provided for educational and development purposes. Financial trading involves substantial risk, and you can lose money. You must validate, test, and monitor every component (data quality, model integrity, execution logic, and operational safeguards) before using it with real capital.

