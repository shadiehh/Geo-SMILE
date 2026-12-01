"""Put the Hull case-study root and every code folder on sys.path, so tests import modules by name."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # repo root (tests/case_studies/hull/conftest.py -> root)
HULL = ROOT / "case_studies" / "hull"
for path in [HULL] + [HULL / d for d in ("core", "experiments", "evaluation", "figures")]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
