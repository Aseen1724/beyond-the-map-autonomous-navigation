"""Convenience script to run Beyond the Map autonomous navigation from repo root."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from beyond_the_map.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
