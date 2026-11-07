"""LLM-generated content for the City Planner card (Chapter 6).

Kept for the existing commands and file references; the work is done by
generate_card_narrative.py, which writes planner_card_llm.json and
planner_card_llm_content_<provider>.tex as before.

    python generate_planner_card_narrative.py [--force] [--openai-model gpt-4.1]
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Hull code lives in role folders (core/, experiments/, ...); put them all on the path.
_HULL = _Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_HULL / _d) for _d in ('core', 'experiments', 'evaluation', 'figures', 'legacy') if str(_HULL / _d) not in _sys.path]

import sys

from generate_card_narrative import main

if __name__ == "__main__":
    main(["--stakeholder", "planner", *sys.argv[1:]])
