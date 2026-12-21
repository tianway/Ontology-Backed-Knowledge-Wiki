from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
QA_TESTS = Path(__file__).resolve().parent
for path in (str(SRC), str(QA_TESTS)):
    if path not in sys.path:
        sys.path.insert(0, path)
