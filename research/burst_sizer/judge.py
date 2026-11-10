"""046 T011: the pre-registered verdict -> verdict.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.burst_sizer.judge

INSTRUMENT_FAILED short-circuits before any P&L is read. Exit 2 if refused.
"""
from __future__ import annotations

import json
import sys

from research.burst_sizer import common as C

ALL_RUN = tuple(C.R(r) for r in C.VARIANTS[C.VARIANT]["runs"]) if C.VARIANT else (
    "bs_neutral", "bs_free", "bs_placebo", "w_free_y22", "bs_free_y22", "bs_cs_free")


def decide(instrument_ok: bool, main: dict, placebo: dict, e0_delta: float | None) -> dict:
    """The rule (preregistration.json "rule"). main / placebo are judge_one outputs vs w_free."""
    if not instrument_ok:
        return {"verdict": "INSTRUMENT_FAILED", "why": ["instrument"]}
    why = []
    if main["verdict"] == "INCONCLUSIVE":
        return {"verdict": "INCONCLUSIVE", "why": ["judge_one inconclusive"]}
    if main["verdict"] != "PASS":
        why.append(f"judge_one {main['verdict']}: {main.get('failed')}")
    if main["paired"]["verdict"] != "IMPROVED":
        why.append(f"paired {main['paired']['verdict']}")
    if not (main["paired"]["delta_pp"] or 0) > (placebo["paired"]["delta_pp"] or 0):
        why.append("placebo >= sizer")
    if e0_delta is None or e0_delta < 0:
        why.append(f"E0 delta {e0_delta}")
    if why:
        return {"verdict": "FAIL", "why": why}
    if min(main["early_gain_pp"], main["late_gain_pp"]) < 1.0:
        return {"verdict": "INCONCLUSIVE", "why": ["a half gain < 1 pp"]}
    return {"verdict": "PASS", "why": []}


def e0_delta() -> dict:
    from evaluation.pool import pool

    a, c = pool(C.plan(C.R("bs_free_y22"))), pool(C.plan(C.R("w_free_y22")))
    if a["folds_missing"] or c["folds_missing"]:
        return {"delta_pp": None, "missing": a["folds_missing"] + c["folds_missing"]}
    pa = sum(f["return_pct"] or 0.0 for f in a["per_fold"])
    pc = sum(f["return_pct"] or 0.0 for f in c["per_fold"])
    return {"bs_free_y22_pp": round(pa, 4), "w_free_y22_pp": round(pc, 4), "delta_pp": round(pa - pc, 4),
            "trades": [a["n_trades_pooled"], c["n_trades_pooled"]]}


def main() -> int:
    from research.leak_oracle.common import _git
    from research.nnnc_switches.judge import judge_one

    bad = C.refusals(ALL_RUN)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    pr = json.loads(C.PREREG.read_text())
    pr["min_control_trades"] = pr["rule"]["min_control_trades"]
    ins = json.loads(C.INSTRUMENT.read_text()) if C.INSTRUMENT.exists() else {"ok": False}
    out = {"rule_commit": _git("log", "-1", "--format=%H", "--", str(C.PREREG.relative_to(C.STRAT))),
           "instrument_ok": bool(ins.get("ok"))}
    if not ins.get("ok"):
        out.update(decide(False, {}, {}, None))
    else:
        main_ = judge_one(pr, C.R("bs_free"), C.R("w_free"))
        plac = judge_one(pr, C.R("bs_placebo"), C.R("w_free"))
        e0 = e0_delta()
        out.update(decide(True, main_, plac, e0["delta_pp"]))
        out.update(bs_free=main_, bs_placebo=plac, e0=e0)
        if not C.VARIANT:
            out["exploratory"] = {"bs_cs_free_vs_cs_free": judge_one(pr, "bs_cs_free", "cs_free"),
                                  "bs_cs_free_vs_bs_free": judge_one(pr, "bs_cs_free", "bs_free")}
    C.write_json(C.VERDICT, out)
    print(f"VERDICT: {out['verdict']} {out['why']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
