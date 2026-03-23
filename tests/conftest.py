from __future__ import annotations

import sys
from pathlib import Path


# Ensure `infra/`, `agents/`, etc can be imported as top-level modules.
PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

