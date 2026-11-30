"""Repository paths and import locations shared by every validation-experiment script.

Importing this module has two effects: it puts the repository's code
directories on ``sys.path`` and it creates the output directories. Nothing is
machine specific; every location is derived from this file's position, and the
two that hold large generated files can be redirected with environment
variables.

    GEOSMILE_OUT   directory for coalition arrays and coefficient files
                   (default: ``validation_experiments/out``)
    GEOSMILE_FIG   directory for generated figures (default: ``validation_experiments/figures``)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
P1 = SCRIPTS.parent                       # validation_experiments/
ROOT = P1.parent                          # repository root
CITY = ROOT / "chicago_seattle"           # Seattle and Chicago data + shared modules
HULL = ROOT / "hull"                      # Hull data + modules

OUT = Path(os.environ.get("GEOSMILE_OUT", P1 / "out"))
FIG = Path(os.environ.get("GEOSMILE_FIG", P1 / "figures"))
TABLES = P1 / "tables"
CONFIG = P1 / "config"
PROTOCOL = CONFIG / "protocol.json"
LOGS = P1 / "logs"

for _d in (OUT, FIG, TABLES, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

_CODE_DIRS = [SCRIPTS, CITY] + [HULL / d for d in ("core", "experiments", "evaluation", "figures")]
for _p in reversed(_CODE_DIRS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
