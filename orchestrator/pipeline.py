from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import aiohttp
import numpy as np

from agents.postmortem_agent import PostmortemAgent
from agents.prediction_agent import PredictionAgent
from agents.research_agent import ResearchAgent
from agents.risk_agent import PortfolioState, RiskAgent
from agents.scan_agent import scan_snapshot
from execution.execution_engine import ExecutionEngine
from execution.tradingview_bridge import TradingViewBridge
from infra.config_loader import Settings
from infra.logging import get_logger
from infra.metrics import Metrics, Timer
from data_layer.caching import create_cache
from data_layer.crypto_data import CryptoDataClient
from data_layer.macro_data import MacroDataClient
from data_layer.models import NormalizedMarketSnapshot
from data_layer.stock_data import StockDataClient
from data_layer.sentiment_data import SentimentDataClient
from models.inference import ModelManager
from strategies.crypto_strategy import (
    choose_best_crypto_strategy,
    mean_reversion_strategy,
    momentum_strategy,
)
from strategies.equity_strategy import (
    breakout_strategy,
    choose_best_equity_strategy,
    earnings_drift_strategy,
)

logger = get_logger(__name__)


def _slice_recent_bars(snapshot: NormalizedMarketSnapshot, n: int = 50) -> NormalizedMarketSnapshot:
    bars = snapshot.ohlcv.bars[-n:]
    return NormalizedMarketSnapshot(
        symbol=snapshot.symbol,
        asset_class=snapshot.asset_class,
        timeframe=snapshot.timeframe,
        ohlcv=snapshot.ohlcv.model_copy(update={"bars": bars}),
        orderbook=snapshot.orderbook,
        sentiment=snapshot.sentiment,
        macro=snapshot.macro,
    )


def _get_last_close(snapshot: NormalizedMarketSnapshot) -> float:
    return float(snapshot.ohlcv.bars[-1].close)


async def _build_snapshot(
    *,
    item: Any,
    crypto_client: CryptoDataClient,
    stock_client: StockDataClient,
    sentiment_client: SentimentDataClient,
    macro_client: MacroDataClient,
) -> NormalizedMarketSnapshot:
    # Fetch OHLCV + optional orderbook for a consistent scan loop.
    if item.asset_class == "crypto":
        ohlcv = await crypto_client.fetch_ohlcv(
            exchange=item.preferred_exchange or "binance",
            symbol=item.symbol,
            timeframe=item.timeframe,
            limit=200,
        )
        # Orderbook imbalance can help scan. Failure is non-fatal.
        try:
            orderbook = await crypto_client.fetch_orderbook_snapshot(
                exchange=item.preferred_exchange or "binance",
                symbol=item.symbol,
                depth=50,
            )
        except Exception:
            orderbook = None

    else:
        ohlcv = await stock_client.fetch_ohlcv(symbol=item.symbol, timeframe=item.timeframe, limit=250)
        orderbook = None

    # Sentiment + macro are optional; pipeline should never hard-fail on them.
    # In this starter, data sources are driven by `settings.data.sentiment` / `settings.data.macro` dictionaries.
    # Those dicts are resolved in the main pipeline where settings exist.
    return NormalizedMarketSnapshot(
        symbol=item.symbol,
        asset_class=item.asset_class,
        timeframe=item.timeframe,
        ohlcv=ohlcv,
        orderbook=orderbook,
        sentiment=[],
        macro=[],
    )


@dataclass
class TradingPipeline:
    settings: Settings
    _metrics: Metrics | None = None

    async def _create_components(self) -> tuple[
        aiohttp.ClientSession,
        Any,
        Any,
        Any,
        Any,
        RiskAgent,
        ExecutionEngine,
        ResearchAgent,
        PredictionAgent,
        PostmortemAgent,
        PortfolioState,
    ]:
        cache = await create_cache(
            enabled=bool(self.settings.cache.enabled),
            redis_url=self.settings.cache.redis_url,
        )

        import os

        session = aiohttp.ClientSession()

        crypto_client = CryptoDataClient(
            binance_base_url=self.settings.data.crypto.get("binance", {}).get("base_url", "https://api.binance.com"),
            coinbase_base_url=self.settings.data.crypto.get("coinbase", {}).get("base_url", "https://api.exchange.coinbase.com"),
            session=session,
            cache=cache if self.settings.cache.enabled else None,
        )

        stock_client = StockDataClient(
            yahoo_base_url=self.settings.data.stock.get("yahoo", {}).get("base_url", "https://query1.finance.yahoo.com"),
            polygon_base_url=self.settings.data.stock.get("polygon", {}).get("base_url", "https://api.polygon.io"),
            polygon_api_key=os.getenv(self.settings.data.stock.get("polygon", {}).get("key_env", "POLYGON_KEY")),
            session=session,
            cache=cache if self.settings.cache.enabled else None,
        )

        sentiment_client = SentimentDataClient(session=session, cache=cache if self.settings.cache.enabled else None)
        macro_client = MacroDataClient(session=session, cache=cache if self.settings.cache.enabled else None)

        research_agent = ResearchAgent()
        risk_agent = RiskAgent(settings=self.settings)

        model_cfg = self.settings.models.xgboost
        model_manager = ModelManager(classifier_path=model_cfg.classifier_path, regressor_path=model_cfg.regressor_path)
        prediction_agent = PredictionAgent(model_manager=model_manager)

        tv_bridge = TradingViewBridge(
            webhook_url=self.settings.tradingview.webhook_url,
            timeout_seconds=self.settings.tradingview.timeout_seconds,
        )

        brokers_by_asset_class: dict[str, Any] | None = None
        if not self.settings.paper_trading:
            brokers_by_asset_class = {}
            # Read env vars per broker adapter.
            from execution.alpaca_broker import AlpacaBroker
            from execution.binance_broker import BinanceBroker
            from execution.coinbase_broker import CoinbaseBroker

            binance_key = os.getenv(self.settings.brokers.binance.key_env)
            binance_secret = os.getenv(self.settings.brokers.binance.secret_env)
            if binance_key and binance_secret:
                brokers_by_asset_class["crypto"] = BinanceBroker(api_key=binance_key, api_secret=binance_secret)
            else:
                coinbase_key = os.getenv(self.settings.brokers.coinbase.key_env)
                coinbase_secret = os.getenv(self.settings.brokers.coinbase.secret_env)
                coinbase_passphrase = os.getenv(self.settings.brokers.coinbase.passphrase_env)
                if coinbase_key and coinbase_secret and coinbase_passphrase:
                    brokers_by_asset_class["crypto"] = CoinbaseBroker(
                        api_key=coinbase_key,
                        api_secret=coinbase_secret,
                        api_passphrase=coinbase_passphrase,
                        base_url=self.settings.brokers.coinbase.base_url,
                    )

            alpaca_key = os.getenv(self.settings.brokers.alpaca.key_env)
            alpaca_secret = os.getenv(self.settings.brokers.alpaca.secret_env)
            if alpaca_key and alpaca_secret:
                brokers_by_asset_class["equity"] = AlpacaBroker(
                    api_key=alpaca_key,
                    api_secret=alpaca_secret,
                    base_url=self.settings.brokers.alpaca.base_url,
                )

        execution_engine = ExecutionEngine(
            paper_trading=self.settings.paper_trading,
            tradingview_bridge=tv_bridge,
            brokers_by_asset_class=brokers_by_asset_class,
        )

        postmortem_agent = PostmortemAgent()
        portfolio_state = PortfolioState(
            current_drawdown_fraction=0.0,
            portfolio_value=100_000.0,
            current_position_fractions={},
            correlation_by_symbol_pair={},
        )

        return (
            session,
            crypto_client,
            stock_client,
            sentiment_client,
            macro_client,
            risk_agent,
            execution_engine,
            research_agent,
            prediction_agent,
            postmortem_agent,
            portfolio_state,
        )

    async def _fetch_sentiment_bundle(self, *, sentiment_client: SentimentDataClient) -> list[Any]:
        sentiment_cfg = self.settings.data.sentiment or {}
        rss_feeds: list[str] = [str(x) for x in sentiment_cfg.get("rss_feeds") or []]
        reddit_queries: list[str] = [str(x) for x in sentiment_cfg.get("reddit_queries") or []]
        twitter_queries: list[str] = [str(x) for x in sentiment_cfg.get("twitter_queries") or []]

        tasks: list[asyncio.Task[list[Any]]] = []
        for f in rss_feeds:
            tasks.append(asyncio.create_task(sentiment_client.fetch_rss(feed_url=f, max_items=10)))
        for q in reddit_queries:
            tasks.append(asyncio.create_task(sentiment_client.fetch_reddit_search(query=q, limit=10)))
        for q in twitter_queries:
            tasks.append(asyncio.create_task(sentiment_client.fetch_twitter_mock(query=q, limit=10)))

        if not tasks:
            return []
        bundles = await asyncio.gather(*tasks, return_exceptions=True)
        out: list[Any] = []
        for b in bundles:
            if isinstance(b, Exception):
                logger.warning("Sentiment fetch failed", extra={"extra": {"error": str(b)}})
                continue
            out.extend(b)
        return out

    async def _fetch_macro_bundle(self, *, macro_client: MacroDataClient) -> list[Any]:
        macro_cfg = self.settings.data.macro or {}
        fred_series: list[str] = [str(x) for x in macro_cfg.get("fred_series") or []]
        tasks: list[asyncio.Task[list[Any]]] = []
        for sid in fred_series:
            tasks.append(asyncio.create_task(macro_client.fetch_fred_series(series_id=sid)))
        if not tasks:
            return []
        bundles = await asyncio.gather(*tasks, return_exceptions=True)
        out: list[Any] = []
        for b in bundles:
            if isinstance(b, Exception):
                logger.warning("Macro fetch failed", extra={"extra": {"error": str(b)}})
                continue
            out.extend(b)
        return out

    async def _compute_correlation(self, snapshots: dict[str, NormalizedMarketSnapshot]) -> dict[str, float]:
        # Correlation of log returns across recent bars between symbols.
        symbols = list(snapshots.keys())
        series = {}
        for s in symbols:
            bars = snapshots[s].ohlcv.bars
            closes = [float(b.close) for b in bars[-80:]]
            if len(closes) < 20:
                continue
            rets = np.diff(np.log(closes))
            if len(rets) > 0:
                series[s] = rets

        corr_map: dict[str, float] = {}
        keys = list(series.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a = keys[i]
                b = keys[j]
                # Align by min length
                la = series[a]
                lb = series[b]
                n = min(len(la), len(lb))
                if n < 10:
                    continue
                a_seg = la[-n:]
                b_seg = lb[-n:]
                if float(np.std(a_seg)) < 1e-12 or float(np.std(b_seg)) < 1e-12:
                    continue
                c = float(np.corrcoef(a_seg, b_seg)[0, 1])
                if not np.isfinite(c):
                    continue
                corr_map[f"{a}|{b}"] = c
                corr_map[f"{b}|{a}"] = c
        return corr_map

    async def run_forever(self) -> None:
        if self._metrics is None:
            self._metrics = Metrics()
        metrics = self._metrics

        loop = 0
        max_cycles = int(self.settings.pipeline.max_cycles)
        interval_seconds = float(self.settings.pipeline.interval_seconds)

        (
            session,
            crypto_client,
            stock_client,
            sentiment_client,
            macro_client,
            risk_agent,
            execution_engine,
            research_agent,
            prediction_agent,
            postmortem_agent,
            portfolio_state,
        ) = await self._create_components()

        try:
            while True:
                loop += 1
                if max_cycles > 0 and loop > max_cycles:
                    break

                cycle_ts = datetime.now(tz=timezone.utc).isoformat()
                metrics.incr("cycles_total")
                outcomes = []

                with Timer(metrics, "cycle_total_ms"):
                    try:
                        # Fetch shared sentiment + macro bundles once per cycle (reduces rate pressure).
                        sentiment_bundle = await self._fetch_sentiment_bundle(sentiment_client=sentiment_client)
                        macro_bundle = await self._fetch_macro_bundle(macro_client=macro_client)

                        # Fetch OHLCV snapshots concurrently.
                        fetch_tasks: list[asyncio.Task[NormalizedMarketSnapshot]] = []
                        for item in self.settings.universe.items:
                            fetch_tasks.append(
                                asyncio.create_task(
                                    _build_snapshot(
                                        item=item,
                                        crypto_client=crypto_client,
                                        stock_client=stock_client,
                                        sentiment_client=sentiment_client,
                                        macro_client=macro_client,
                                    )
                                )
                            )

                        snaps_list = await asyncio.gather(*fetch_tasks, return_exceptions=True)
                        snaps_by_symbol: dict[str, NormalizedMarketSnapshot] = {}
                        for snap in snaps_list:
                            if isinstance(snap, Exception):
                                logger.warning("Snapshot fetch failed", extra={"extra": {"error": str(snap)}})
                                continue
                            # Attach cycle-wide sentiment/macro
                            snap.sentiment = sentiment_bundle
                            snap.macro = macro_bundle
                            snaps_by_symbol[snap.symbol] = snap

                        # Update correlations for risk sizing.
                        try:
                            portfolio_state.correlation_by_symbol_pair = await self._compute_correlation(snaps_by_symbol)
                        except Exception:
                            logger.exception("Correlation computation failed")

                        # Run scan->research->predict->strategy->risk->execute
                        for item in self.settings.universe.items:
                            snap = snaps_by_symbol.get(item.symbol)
                            if not snap:
                                continue
                            snap = _slice_recent_bars(snap, n=120)

                            signals = await scan_snapshot(snap)
                            if not signals:
                                metrics.incr("scan_no_signals")
                                continue
                            market_signal = max(signals, key=lambda s: s.score)

                            prediction_start = datetime.now(tz=timezone.utc)
                            with Timer(self._metrics, "research_ms"):
                                research = await research_agent.run(snapshot=snap, market_signal=market_signal)

                            with Timer(metrics, "prediction_ms"):
                                prediction = await prediction_agent.run(
                                    snapshot=snap,
                                    market_signal=market_signal,
                                    research=research,
                                )

                            # Strategy selection
                            if snap.asset_class == "crypto":
                                if market_signal.recommended_strategy == "momentum":
                                    trade_signal = momentum_strategy(
                                        symbol=snap.symbol,
                                        prediction=prediction,
                                        market_signal=market_signal,
                                        research=research,
                                    )
                                elif market_signal.recommended_strategy == "mean_reversion":
                                    trade_signal = mean_reversion_strategy(
                                        symbol=snap.symbol,
                                        prediction=prediction,
                                        market_signal=market_signal,
                                        research=research,
                                    )
                                else:
                                    trade_signal = choose_best_crypto_strategy(
                                        symbol=snap.symbol,
                                        prediction=prediction,
                                        market_signal=market_signal,
                                        research=research,
                                    )
                            else:
                                if market_signal.recommended_strategy == "breakout":
                                    trade_signal = breakout_strategy(
                                        symbol=snap.symbol,
                                        prediction=prediction,
                                        market_signal=market_signal,
                                        research=research,
                                    )
                                elif market_signal.recommended_strategy == "earnings_drift":
                                    trade_signal = earnings_drift_strategy(
                                        symbol=snap.symbol,
                                        prediction=prediction,
                                        market_signal=market_signal,
                                        research=research,
                                    )
                                else:
                                    trade_signal = choose_best_equity_strategy(
                                        symbol=snap.symbol,
                                        prediction=prediction,
                                        market_signal=market_signal,
                                        research=research,
                                    )

                            # Risk + execution price
                            with Timer(metrics, "risk_assess_ms"):
                                risk_assessment = risk_agent.assess(
                                    trade_signal=trade_signal,
                                    prediction=prediction,
                                    portfolio=portfolio_state,
                                    metrics=metrics,
                                )

                            if risk_assessment.position_fraction <= 0.0:
                                metrics.incr("risk_filtered_total")
                                continue

                            execution_price = _get_last_close(snap)
                            with Timer(metrics, "execution_ms"):
                                outcome = await execution_engine.execute(
                                    trade_signal=trade_signal,
                                    risk=risk_assessment,
                                    prediction=prediction,
                                    execution_price=execution_price,
                                    portfolio=portfolio_state,
                                )
                            outcomes.append(outcome)

                            # Update simple position fraction book (paper mode and basic live sizing).
                            portfolio_state.current_position_fractions[str(outcome.symbol)] = (
                                portfolio_state.current_position_fractions.get(outcome.symbol, 0.0) + risk_assessment.position_fraction
                            )

                        with Timer(metrics, "postmortem_ms"):
                            await postmortem_agent.run(outcomes)

                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        logger.exception("Pipeline cycle failed", extra={"extra": {"error": str(e), "cycle": cycle_ts}})

                # Log cycle metrics
                try:
                    snapshot = metrics.snapshot()
                    logger.info(
                        "cycle_metrics",
                        extra={"extra": {"cycle": cycle_ts, "metrics": snapshot}},
                    )
                except Exception:
                    logger.exception("Failed to log metrics snapshot")

                await asyncio.sleep(interval_seconds)
        finally:
            try:
                await session.close()
            except Exception:
                logger.exception("Failed to close aiohttp session")

