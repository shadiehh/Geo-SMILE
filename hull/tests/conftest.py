"""Put the Hull root and every code folder on sys.path, so tests import modules by name."""

import sys
from pathlib import Path

HULL = Path(__file__).resolve().parents[1]
for path in [HULL] + [HULL / d for d in ("core", "experiments", "evaluation", "figures", "legacy")]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
