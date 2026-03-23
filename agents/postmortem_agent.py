from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from execution.order_tracker import TradeOutcome
from infra.logging import get_logger
from infra.storage import append_jsonl


logger = get_logger(__name__)


@dataclass
class PostmortemLearning:
    symbol: str
    strategy: str
    direction: str
    timestamp: str
    failure_reason: str
    failure_code: str
    risk_flags: list[str]
    model_confidence: Optional[float]
    model_probability_up: Optional[float]
    expected_return: Optional[float]


class PostmortemAgent:
    def __init__(self, *, learnings_dir: str = "learned_failures") -> None:
        self.learnings_dir = Path(learnings_dir)

    def classify(self, outcome: TradeOutcome) -> tuple[str, str]:
        if outcome.status in {"rejected", "cancelled"}:
            if outcome.failure_reason:
                return outcome.failure_reason, "execution_rejected"
            return "execution_rejected", "execution_rejected"

        # Only classify pnl-related failures when pnl exists
        if outcome.pnl is not None and outcome.pnl < 0:
            if "low_confidence" in outcome.risk_flags:
                return "negative_pnl_low_confidence", "model_miscalibration"
            if any(flag.startswith("corr_reduce") for flag in outcome.risk_flags):
                return "negative_pnl_correlation_risk", "correlation_underestimated"
            if outcome.expected_return is not None and outcome.expected_return < 0:
                return "negative_pnl_expected_return_negative", "prediction_sign_error"
            return "negative_pnl", "negative_pnl"

        return "unclassified", "unclassified"

    async def run(self, outcomes: list[TradeOutcome]) -> None:
        if not outcomes:
            return

        learnings: list[dict[str, object]] = []
        for o in outcomes:
            failure_text, failure_code = self.classify(o)
            if failure_code in {"unclassified"}:
                continue
            learnings.append(
                PostmortemLearning(
                    symbol=o.symbol,
                    strategy=o.strategy,
                    direction=o.direction,
                    timestamp=datetime.now(tz=timezone.utc).isoformat(),
                    failure_reason=failure_text,
                    failure_code=failure_code,
                    risk_flags=o.risk_flags,
                    model_confidence=o.confidence,
                    model_probability_up=o.probability_up,
                    expected_return=o.expected_return,
                ).__dict__
            )

        if not learnings:
            return

        day_bucket = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
        out_path = self.learnings_dir / f"{day_bucket}.jsonl"
        append_jsonl(out_path, learnings)
        logger.info("Postmortem stored learnings", extra={"extra": {"count": len(learnings), "path": str(out_path)}})

