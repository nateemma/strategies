"""Head sizer study: the per-fold agree threshold for cs_prof / cs_flmix -- the HGB sizer's pick and verify
(research/hgb_sizer/pick.py: cs_aro's rule) on plan_cs_<arm>.json and the arm's score tables. The plan is
passed explicitly (hgb_sizer.pick binds its plan as a default argument).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.head_sizer.pick --arm prof --fold f00 [--verify]
"""
from __future__ import annotations

import argparse
import json

from research.head_sizer.signals import out_dir
from research.hgb_sizer import pick as HP


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["prof", "flmix", "nnmt2", "nnmt2a", "nnmt2b", "nnmt2d", "nnmt2e"])
    ap.add_argument("--fold", required=True, help="exactly one fold id")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args(argv)
    plan = HP.CP.FOLDS / f"plan_cs_{a.arm}.json"
    HP.OUT = out_dir(a.arm)                 # read at call time inside pick()
    if a.verify:
        return 0 if HP.verify(a.fold, plan) else 1
    t, extra = HP.pick(a.fold, plan)
    print(f"cs_{a.arm} {a.fold}: threshold {HP.CP.store(plan, a.fold, t, extra)} {json.dumps(extra)}")
    return 0 if not extra["tail_leak_pairs"] and not extra["run_starts_without_hgb_p"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
