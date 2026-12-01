"""Repository paths and import locations shared by every validation-experiment script.

Importing this module has two effects: it puts the repository's code
directories on ``sys.path`` and it creates the output directories. Nothing is
machine specific; every location is derived from this file's position, so
the same module works whether it's imported from ``case_studies/_shared/``,
``case_studies/hull/``, ``case_studies/chicago/`` or ``case_studies/seattle/``
(each has an identical copy, so every script can be run standalone without a
PYTHONPATH).

    GEOSMILE_OUT   directory for coalition arrays and coefficient files
                   (default: ``case_studies/_shared/out``)
    GEOSMILE_FIG   directory for generated figures
                   (default: ``case_studies/_shared/figures``)

P1, OUT, FIG, TABLES, CONFIG, PROTOCOL, LOGS, HULL and CITY are kept as named
attributes (not just derived inline) because many scripts reference them by
name. HULL and CITY are code+data locations (case_studies/hull,
case_studies/_shared); the curated, published figures and tables that went
into the paper live separately, under
reproducibility/geosmile_methodology_paper/ -- P1/OUT/FIG/TABLES is where a
script run writes when you re-run it, which is the same place the currently
committed out/figures/tables already are, so a fresh run's diff against git
is exactly what changed.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent.parent                # repository root (case_studies/<x>/_paths.py -> root)
CS = ROOT / "case_studies"

HULL = CS / "hull"
CITY = CS / "_shared"                       # Seattle and Chicago shared data + modules
P1 = CS / "_shared"                         # where out/figures/tables/config/logs live

OUT = Path(os.environ.get("GEOSMILE_OUT", P1 / "out"))
FIG = Path(os.environ.get("GEOSMILE_FIG", P1 / "figures"))
TABLES = P1 / "tables"
LOGS = P1 / "logs"
CONFIG = P1 / "config"
PROTOCOL = CONFIG / "protocol.json"

for _d in (OUT, FIG, TABLES, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

_CODE_DIRS = [CS / "_shared", CS / "chicago", CS / "seattle", CS / "hull"] + [
    CS / "hull" / d for d in ("core", "experiments", "evaluation", "figures")
]
for _p in reversed(_CODE_DIRS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
