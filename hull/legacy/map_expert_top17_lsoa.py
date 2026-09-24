"""Compatibility shim: expert maps now use top-20 (see map_expert_top20_lsoa)."""

import sys as _sys
from pathlib import Path as _Path

# Hull code lives in role folders (core/, experiments/, ...); put them all on the path.
_HULL = _Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_HULL / _d) for _d in ('core', 'experiments', 'evaluation', 'figures', 'legacy') if str(_HULL / _d) not in _sys.path]

from map_expert_top20_lsoa import run

__all__ = ["run"]
