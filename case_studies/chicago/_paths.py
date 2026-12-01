"""Repository paths and import locations shared by every validation-experiment script.

Importing this module has two effects: it puts the repository's code
directories on ``sys.path`` and it creates the output directories. Nothing is
machine specific; every location is derived from this file's position, so
the same module works whether it's imported from ``case_studies/_shared/``,
``case_studies/hull/``, ``case_studies/chicago/`` or ``case_studies/seattle/``
(each has an identical copy, so every script can be run standalone without a
PYTHONPATH). The two directories that hold large generated files can be
redirected with environment variables.

Fresh runs never write into the curated, published results under
``results/<city>/`` -- they write into ``case_studies/_shared/
_regenerated_outputs/`` instead, so re-running a script can never silently
overwrite a published number. Compare the two if you want to check
reproducibility.

    GEOSMILE_OUT   directory for coalition arrays and coefficient files
                   (default: ``case_studies/_shared/_regenerated_outputs/out``)
    GEOSMILE_FIG   directory for generated figures
                   (default: ``case_studies/_shared/_regenerated_outputs/figures``)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent.parent               # repository root (case_studies/<x>/_paths.py -> root)
CS = ROOT / "case_studies"

REGEN = CS / "_shared" / "_regenerated_outputs"
OUT = Path(os.environ.get("GEOSMILE_OUT", REGEN / "out"))
FIG = Path(os.environ.get("GEOSMILE_FIG", REGEN / "figures"))
TABLES = REGEN / "tables"
LOGS = REGEN / "logs"
CONFIG = CS / "_shared" / "config"
PROTOCOL = CONFIG / "protocol.json"

for _d in (OUT, FIG, TABLES, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

_CODE_DIRS = [CS / "_shared", CS / "chicago", CS / "seattle", CS / "hull"] + [
    CS / "hull" / d for d in ("core", "experiments", "evaluation", "figures")
]
for _p in reversed(_CODE_DIRS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
