"""054: the pre-registered verdict -> verdict.json. INSTRUMENT_FAILED short-circuits before any P&L is read.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_sizer.judge
"""
from __future__ import annotations

import json
import sys

from research.depth_sizer import common as C
from research.depth_sizer.instrument import OWN


def decide(instrument_ok: bool, main: dict, placebo: dict) -> dict:
    if not instrument_ok:
        return {"verdict": "INSTRUMENT_FAILED", "why": ["instrument"]}
    if main["verdict"] == "INCONCLUSIVE":
        return {"verdict": "INCONCLUSIVE", "why": ["judge_one inconclusive"]}
    why = []
    if main["verdict"] != "PASS":
        why.append(f"judge_one {main['verdict']}: {main.get('failed')}")
    if main["paired"]["verdict"] != "IMPROVED":
        why.append(f"paired {main['paired']['verdict']}")
    if not (main["paired"]["delta_pp"] or 0) > (placebo["paired"]["delta_pp"] or 0):
        why.append("placebo >= sizer")
    if why:
        return {"verdict": "FAIL", "why": why}
    if min(main["early_gain_pp"], main["late_gain_pp"]) < 1.0:
        return {"verdict": "INCONCLUSIVE", "why": ["a half gain < 1 pp"]}
    return {"verdict": "PASS", "why": []}


def joint(j: dict) -> str:
    if j["verdict"] == "INCONCLUSIVE":
        return "INCONCLUSIVE"
    return "ADDS" if j["verdict"] == "PASS" and j["paired"]["verdict"] == "IMPROVED" else "NO_ADD"


def main() -> int:
    from research.nnnc_switches.judge import judge_one

    bad = C.refusals(OWN)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    pr = json.loads(C.PREREG.read_text())
    pr["min_control_trades"] = pr["rule"]["min_control_trades"]
    ins = json.loads(C.INSTRUMENT.read_text()) if C.INSTRUMENT.exists() else {"ok": False}
    out = {"rule_commit": C._git("log", "-1", "--format=%H", "--", str(C.PREREG.relative_to(C.STRAT))),
           "instrument_ok": bool(ins.get("ok"))}
    if not ins.get("ok"):
        out.update(decide(False, {}, {}))
    else:
        m, p = judge_one(pr, C.R("d3_free_b150w"), "w_free_b150w"), judge_one(pr, C.R("d3_placebo_b150w"), "w_free_b150w")
        j = judge_one(pr, C.R("d3bs_free_b150w35"), "bs_free_b150w35")
        out.update(decide(True, m, p))
        out.update(d3_free=m, d3_placebo=p, joint_vs_burst=j, joint=joint(j),
                   burst_vs_width_35=judge_one(pr, "bs_free_b150w35", "w_free_b150w35"))
    C.write_json(C.VERDICT, out)
    print(f"VERDICT: {out['verdict']} {out['why']}  joint: {out.get('joint')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
