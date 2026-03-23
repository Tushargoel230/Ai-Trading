from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone

import pytest

from agents.postmortem_agent import PostmortemAgent
from execution.order_tracker import TradeOutcome


@pytest.mark.asyncio
async def test_postmortem_agent_classifies_rejected_trade_and_writes_jsonl(tmp_path: Path) -> None:
    agent = PostmortemAgent(learnings_dir=str(tmp_path))

    outcome = TradeOutcome(
        symbol="BTCUSDT",
        asset_class="crypto",
        strategy="crypto_momentum",
        direction="long",
        action="buy",
        quantity=0.0,
        status="rejected",
        failure_reason="hold_or_zero_sizing",
        broker_order_id=None,
        probability_up=0.4,
        expected_return=-0.01,
        confidence=0.1,
        risk_flags=["hold"],
    )

    await agent.run([outcome])

    # file name is based on current UTC date
    day_bucket = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    out_path = tmp_path / f"{day_bucket}.jsonl"
    assert out_path.exists()
    content = out_path.read_text(encoding="utf-8")
    assert "hold_or_zero_sizing" in content or "execution_rejected" in content

