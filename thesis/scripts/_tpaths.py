"""Shared locations for the thesis figure scripts.

DATA holds the input tables (coefficients, per-unit tables, benchmark values); FIG is where
the figures are written. Both can be moved with GEOSMILE_THESIS_DATA / GEOSMILE_THESIS_FIG.
Importing this module also puts the package, the shared city modules and the Paper 1 scripts
on sys.path.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = Path(os.environ.get("GEOSMILE_THESIS_DATA", REPO / "thesis" / "data"))
FIG = Path(os.environ.get("GEOSMILE_THESIS_FIG", REPO / "thesis" / "figures"))

for p in (HERE, REPO / "src", REPO / "chicago_seattle", REPO / "paper1" / "scripts",
          REPO / "hull" / "core", REPO / "hull" / "experiments",
          REPO / "hull" / "evaluation", REPO / "hull" / "figures"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
