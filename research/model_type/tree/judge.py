"""069 tree: the pre-registered verdict for `cs_tree` -- research/hgb_sizer/judge.py on this folder's
preregistration.json (primary vs w_aro and wf_aro_g24, secondary vs cs_aro).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_type.tree.judge
"""
from __future__ import annotations

from pathlib import Path

from research.hgb_sizer import judge as HJ

HJ.HERE = Path(__file__).resolve().parent
HJ.PREREG = HJ.HERE / "preregistration.json"

if __name__ == "__main__":
    raise SystemExit(HJ.main())
