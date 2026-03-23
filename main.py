import argparse
import asyncio

from infra.config_loader import load_settings
from infra.logging import setup_logging
from orchestrator.pipeline import TradingPipeline


async def _amain() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()

    settings = load_settings(args.config)
    setup_logging(settings.logging.level, json=settings.logging.json_enabled)

    pipeline = TradingPipeline(settings=settings)
    await pipeline.run_forever()


if __name__ == "__main__":
    asyncio.run(_amain())

