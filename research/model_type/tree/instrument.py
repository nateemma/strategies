"""069 tree: research/hgb_sizer's instrument checks on `cs_tree` (tags vs this study's signals_fNN). No P&L.

    PYTHONPATH=. ../../.venv/bin/python -m research.model_type.tree.instrument
"""
from __future__ import annotations

from pathlib import Path

from research.hgb_sizer import instrument as HI
from research.model_type.tree.signals import OUT

if __name__ == "__main__":
    HI.OUT, HI.HERE = OUT, Path(__file__).resolve().parent
    raise SystemExit(HI.main())
