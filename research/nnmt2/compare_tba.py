"""041 follow-up attribution (research/head_sizer/nnmt2a/addendum_resume.json): judge_one between the NNMT2 sizer
arms, descriptive only. Writes research/nnmt2/compare_tba.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.compare_tba
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]
HERE = Path(__file__).resolve().parent
PAIRS = (("cs_nnmt2b", "cs_nnmt2a"), ("cs_nnmt2a", "cs_nnmt2"), ("cs_nnmt2b", "cs_nnmt2"))
KEYS = ("verdict", "failed", "arm_pp", "ctl_pp", "early_gain_pp", "late_gain_pp", "folds_changed")


def main() -> int:
    from research.nnnc_switches.judge import judge_one

    pr = json.loads((STRAT / "research" / "head_sizer" / "nnmt2a" / "preregistration.json").read_text())
    out = {}
    for arm, ctl in PAIRS:
        r = judge_one(pr, arm, ctl)
        s = {k: r.get(k) for k in KEYS} | {"paired": {k: r.get("paired", {}).get(k) for k in ("verdict", "delta_pp", "p")}}
        out[f"{arm} vs {ctl}"] = s
        print(f"{arm} vs {ctl}", json.dumps(s, default=str), flush=True)
    (HERE / "compare_tba.json").write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
