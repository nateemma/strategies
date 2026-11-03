"""Head sizer study: the pre-registered verdict for cs_prof / cs_flmix (<arm>/preregistration.json).

  1. Refuses while the pre-registration is uncommitted or dirty, or if any arm record is older than its commit.
  2. Instrument (<arm>/instrument.json) must pass in both halves; otherwise INCONCLUSIVE, no P&L read.
  3. PASS (PROVISIONAL) = judge_one against cs_aro AND w_aro both PASS; a half gain vs cs_aro under
     small_margin_pp makes a PASS INCONCLUSIVE (seed-2 repeat).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.head_sizer.judge --arm prof
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]

from research.control_sizer import judge as CJ  # noqa: E402

HERE = Path(__file__).resolve().parent


def refusals(prereg: Path, pr: dict) -> list[str]:
    rel = prereg.relative_to(STRAT)
    out = []
    if CJ._git("status", "--porcelain", "--", str(rel)):
        out.append(f"{rel} has uncommitted changes")
    ts = CJ._git("log", "-1", "--format=%ct", "--", str(rel))
    if not ts:
        return out + [f"{rel} is not committed"]
    return out + CJ.refusals(pr, commit_ts=float(ts))


def decide(pr: dict, inst: dict, vs_sizer: dict | None, vs_width: dict | None) -> dict:
    if not inst.get("pass"):
        return {"decision": "INCONCLUSIVE", "reason": "instrument failed; no P&L read"}
    verdicts = {"cs_aro": vs_sizer["verdict"], "w_aro": vs_width["verdict"]}
    gains = {f"{c}_{h}": r.get(f"{h}_gain_pp") for c, r in (("cs_aro", vs_sizer), ("w_aro", vs_width))
             for h in ("early", "late")}
    if "INCONCLUSIVE" in verdicts.values() or "MISSING" in verdicts.values():
        return {"decision": "INCONCLUSIVE", "reason": f"judge_one {verdicts}", "gains": gains}
    if "FAIL" in verdicts.values():
        return {"decision": "FAIL", "reason": f"judge_one {verdicts}", "gains": gains}
    if min(gains["cs_aro_early"], gains["cs_aro_late"]) < pr["small_margin_pp"]:
        return {"decision": "INCONCLUSIVE", "reason": "margin vs cs_aro under small_margin_pp: seed-2 repeat",
                "gains": gains}
    return {"decision": "PASS (PROVISIONAL)", "reason": "both judge_one PASS; seed 2 pending", "gains": gains}


def main(argv=None) -> int:
    from research.nnnc_switches.judge import judge_one

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["prof", "flmix", "nnmt2", "nnmt2a", "nnmt2b", "nnmt2d", "nnmt2e"])
    a = ap.parse_args(argv)
    d = HERE / a.arm
    prereg = d / "preregistration.json"
    pr = json.loads(prereg.read_text())
    bad = refusals(prereg, pr)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    inst = json.loads((d / "instrument.json").read_text())
    vs = vw = None
    if inst.get("pass"):
        vs = judge_one(pr, pr["arm"], pr["comparators"]["incumbent_sizer"])
        vw = judge_one(pr, pr["arm"], pr["comparators"]["width"])
    out = {"label": pr["label"], "decision": decide(pr, inst, vs, vw), "vs_cs_aro": vs, "vs_w_aro": vw}
    print(json.dumps(out["decision"], indent=1, default=str))
    (d / "verdicts.json").write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
