"""050 R8 verdict."""
from __future__ import annotations

import sys

from research.koopman_dmd import common as C
from research.leak_oracle.common import _git


def decide(qu: dict, pj: dict, ga: dict) -> dict:
    if not qu.get("instrument_ok", False):
        return {"verdict": "INSTRUMENT_FAILED", "candidates": []}
    c = [{"name": f"proj_{k}", "label": "SIGNAL"} for k in pj.get("leads", [])]
    c += [{"name": k, "label": "SIZER"} for k in qu.get("passed", [])]
    c += [{"name": k, "label": "GATE"} for k in ga.get("candidates", [])]
    return {"verdict": "CANDIDATES" if c else "NO_CANDIDATE", "candidates": c}


def main() -> int:
    rc = C.refuse()
    if rc:
        return rc
    sr, pj, qu, ga = (C.read(C.RESULTS / f"{n}.json") for n in ("stoprule", "projection", "quantities", "gates"))
    out = decide(qu, pj, ga)
    out["stoprule_lift_adds_return_information"] = sr.get("lift_adds_return_information")
    out["claims"] = {"projection_beats_ar_and_pays": bool(pj.get("leads")),
                     "source_eigenvalue_rule_gate": {k: ga["rows"][k]["pass"] for k in ga.get("rows", {}) if k.startswith("C1_")}}
    out["not_tested"] = {"lyapunov_cbf": "stability proofs / safety constraints of a known controlled system, not signals",
                         "neural_ode": "advantage is irregular sampling; 15m bars are regular",
                         "pinn": "no governing PDE for spot prices"}
    out["rule_commit"] = _git("log", "-1", "--format=%H", "--", str(C.PREREG.relative_to(C.STRAT)))
    C.write_json(C.RESULTS / "verdict.json", out)
    print(f"VERDICT: {out['verdict']} {out['candidates']}; stop rule lift {out['stoprule_lift_adds_return_information']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
