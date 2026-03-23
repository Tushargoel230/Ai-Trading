from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def append_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for r in records:
            rec = dict(r)
            rec.setdefault("_written_at", datetime.now(tz=timezone.utc).isoformat())
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

