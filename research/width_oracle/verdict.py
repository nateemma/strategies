"""044 T028: the verdict, exactly as preregistration.json states.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.width_oracle.verdict

A failed gate is DONT_BUILD_NO_CEILING and an INCONCLUSIVE gate is INCONCLUSIVE; neither reads anything past
the gate. The post-gate rule (043's break-even and achievable skill plus the persistence condition) runs
only if the gate passed; its arms, calibration and predictors exist only in that case (tasks T021-T027).
"""
from __future__ import annotations

import json
import sys

from research.width_oracle import common as C
from research.width_oracle.gate import CELLS, OUT as GATE, refusals

OUT = C.RESULTS / "verdict.json"


def decide(gate: dict) -> str:
    if gate["gate"] == "FAIL":
        return "DONT_BUILD_NO_CEILING"
    if gate["gate"] == "INCONCLUSIVE":
        return "INCONCLUSIVE"
    raise SystemExit("REFUSED: the gate passed; run the ladder, predictors and replay (tasks T021-T027) "
                     "and extend this verdict with 043's break-even rule before reading a verdict")


def main(argv=None) -> int:
    rc = C.refuse_unless_registered([CELLS, GATE])
    if rc:
        return rc
    cells = json.loads(CELLS.read_text())
    instrument = json.loads(C.INSTRUMENT.read_text()) if C.INSTRUMENT.exists() else {}
    bad = refusals(cells, instrument)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 5
    gate = json.loads(GATE.read_text())
    v = decide(gate)
    doc = {"verdict": v, "rule_commit": C._git("log", "-1", "--format=%H", "--", str(C.PREREG.relative_to(C.STRAT))),
           "gate": gate, "gap_perfect_minus_off_net5": {e: x["gap_perfect_minus_off"] for e, x in gate["per_era"].items()}}
    C.write_json(OUT, doc)
    print(f"VERDICT: {v}")
    for e, g in doc["gap_perfect_minus_off_net5"].items():
        print(f"  {e:5s} perfect - off net5 = {g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
