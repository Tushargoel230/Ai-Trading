from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Metrics:
    counts: dict[str, int] = field(default_factory=dict)
    timers_ms: dict[str, list[float]] = field(default_factory=dict)
    gauges: dict[str, Any] = field(default_factory=dict)

    def incr(self, key: str, amount: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + amount

    def set_gauge(self, key: str, value: Any) -> None:
        self.gauges[key] = value

    def observe_ms(self, key: str, ms: float) -> None:
        self.timers_ms.setdefault(key, []).append(ms)

    def snapshot(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        out["counts"] = dict(self.counts)
        out["gauges"] = dict(self.gauges)
        out["timers_ms"] = {
            k: {
                "count": len(v),
                "p50": sorted(v)[len(v) // 2] if v else None,
                "avg": sum(v) / len(v) if v else None,
            }
            for k, v in self.timers_ms.items()
        }
        return out


class Timer:
    def __init__(self, metrics: Metrics, key: str) -> None:
        self._metrics = metrics
        self._key = key
        self._start: float | None = None

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._start is None:
            return
        elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        self._metrics.observe_ms(self._key, elapsed_ms)

