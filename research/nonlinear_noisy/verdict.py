"""049 R9: verdict.json -- INSTRUMENT_FAILED / NO_CANDIDATE / CANDIDATES (SIZER, GATE, SIGNAL); claims 1-3."""
from __future__ import annotations

import sys

from research.leak_oracle.common import _git
from research.nonlinear_noisy import common as C


def decide(fr: dict, pj: dict, qu: dict, ga: dict) -> dict:
    if not qu.get("instrument_ok", False):
        return {"verdict": "INSTRUMENT_FAILED", "candidates": []}
    cands = [{"name": k, "label": "SIZER"} for k in qu.get("passed", [])]
    cands += [{"name": k, "label": "GATE"} for k in ga.get("candidates", [])]
    if pj.get("claim2_holds"):
        cands.append({"name": pj["survivor"]["key"] + " (projection)", "label": "SIGNAL"})
    return {"verdict": "CANDIDATES" if cands else "NO_CANDIDATE", "candidates": cands}


def main() -> int:
    rc = C.refuse()
    if rc:
        return rc
    fr, pj, qu, ga = (C.read(C.RESULTS / f"{n}.json") for n in ("frontier", "projection", "quantities", "gates"))
    out = decide(fr, pj, qu, ga)
    out["claims"] = {
        "1_kalman_emas_fewer_false_crossings": {"holds": bool(fr.get("claim1_holds_any")),
                                                "families": {k: v["holds"] for k, v in fr.get("claim1", {}).items()}},
        "2_velocity_anticipates_crossings": {"holds": bool(pj.get("claim2_holds")),
                                             "share_rows_better": pj.get("share_rows_projection_better"),
                                             "survivor_ba": pj.get("survivor", {}).get("ba"),
                                             "survivor_split_pass": pj.get("survivor", {}).get("pass")},
        "3_slope_certainty_regime_filter": {"holds": bool(ga.get("claim3_holds")), "gate_candidates": ga.get("candidates")}}
    out["rule_commit"] = _git("log", "-1", "--format=%H", "--", str(C.PREREG.relative_to(C.STRAT)))
    C.write_json(C.RESULTS / "verdict.json", out)
    print(f"VERDICT: {out['verdict']} {out['candidates']}; claims {[(k, v['holds']) for k, v in out['claims'].items()]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
