"""Make the frozen pre-refactor implementation importable as the test oracle.

``reference/original_geosmile.py`` and ``original_geosmile_eval.py`` are verbatim
copies of ``chicago_seattle/geosmile.py`` and ``geosmile_eval.py`` as they stood
before the refactor (commit f75c606). They are test fixtures, not package code.
"""

import sys
from pathlib import Path

REFERENCE = Path(__file__).parent / "reference"
if str(REFERENCE) not in sys.path:
    sys.path.insert(0, str(REFERENCE))
