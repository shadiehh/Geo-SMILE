"""Compatibility shim: use map_expert_top20.py."""

import sys as _sys
from pathlib import Path as _Path

# Hull code lives in role folders (core/, experiments/, ...); put them all on the path.
_HULL = _Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_HULL / _d) for _d in ('core', 'experiments', 'evaluation', 'figures', 'legacy') if str(_HULL / _d) not in _sys.path]

from map_expert_top20 import build_expert_top20 as build_custom_expert_top20
from map_expert_top20 import main

__all__ = ["build_custom_expert_top20", "main"]

if __name__ == "__main__":
    main()
