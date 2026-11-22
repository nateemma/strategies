"""069 tree: the per-fold agree threshold for `cs_tree` -- research/hgb_sizer/pick.py's rule on plan_cs_tree.json
and this study's score files. ONE fold per process.

    PYTHONPATH=. ../../.venv/bin/python -m research.model_type.tree.pick --fold f00 [--verify]
"""
from __future__ import annotations

import argparse
import json

from research.control_sizer import pick as CP
from research.hgb_sizer import pick as HP
from research.model_type.tree.signals import OUT, PLAN


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, help="exactly one fold id")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args(argv)
    HP.OUT = OUT
    if a.verify:
        return 0 if HP.verify(a.fold, PLAN) else 1
    t, extra = HP.pick(a.fold, PLAN)
    print(f"cs_tree {a.fold}: threshold {CP.store(PLAN, a.fold, t, extra)} {json.dumps(extra)}")
    return 0 if not extra["tail_leak_pairs"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
