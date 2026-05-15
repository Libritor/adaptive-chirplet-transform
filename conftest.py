"""Make the ``act`` package importable when running the test suite from a
fresh clone, without requiring ``pip install`` first."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
