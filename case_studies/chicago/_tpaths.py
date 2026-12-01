"""Shared locations for the case-study comparison/figure scripts.

DATA holds the input tables (coefficients, per-unit tables, benchmark values); FIG is
where generated figures are written. Both are redirectable with GEOSMILE_CASE_DATA /
GEOSMILE_CASE_FIG. Importing this module also puts the package and every case-study
folder on sys.path, so the same copy works whether it's imported from
case_studies/_shared/, case_studies/hull/, case_studies/chicago/ or case_studies/seattle/.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                  # repository root (case_studies/<x>/_tpaths.py -> root)
CS = ROOT / "case_studies"

DATA = Path(os.environ.get("GEOSMILE_CASE_DATA", CS / "_shared" / "case_data"))
FIG = Path(os.environ.get("GEOSMILE_CASE_FIG", CS / "_shared" / "case_figures"))

for p in (HERE, CS / "_shared", CS / "chicago", CS / "seattle", CS / "hull",
          CS / "hull" / "core", CS / "hull" / "experiments",
          CS / "hull" / "evaluation", CS / "hull" / "figures"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
