"""044 T018: the ceiling gate -- does perfect knowledge of the width-expansion bit pay, in every era?

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.width_oracle.gate

PASS iff in every era perfect net5 > 0 and perfect net5 > off net5 (preregistration.json "gate").
INCONCLUSIVE if an era has < 300 census candidates or a zero-trade off/perfect cell.
"""
from __future__ import annotations

import json
import sys

from research.width_oracle import common as C

CELLS = C.RESULTS / "cells.json"
CENSUS = C.RESULTS / "census.json"
OUT = C.RESULTS / "gate.json"


def refusals(cells: dict, instrument: dict) -> list[str]:
    bad = [f"{t}: missing windows {c['missing_windows']}" for t, c in cells.items()
           if t in ("off", "perfect") and c.get("missing_windows")]
    bad += [f"{t} absent from cells.json" for t in ("off", "perfect") if t not in cells]
    lv = instrument.get("liveness")
    if not lv:
        bad.append("instrument.json has no liveness check (run research.width_oracle.census --check)")
    elif not lv.get("ok"):
        bad.append("instrument liveness check FAILED (instrument.json)")
    return bad


def decide(cells: dict, census: dict) -> dict:
    per = {}
    status = "PASS"
    for era in C.ERAS:
        off, perf = cells["off"]["eras"][era], cells["perfect"]["eras"][era]
        n_cand = census["per_era"][era]["n_candidates"]
        e = {"off_net5": off.get("net5"), "perfect_net5": perf.get("net5"),
             "off_trades": off["n_trades"], "perfect_trades": perf["n_trades"],
             "off_per_trade": off.get("net5_per_trade"), "perfect_per_trade": perf.get("net5_per_trade"),
             "off_net15": off.get("net15"), "perfect_net15": perf.get("net15"),
             "off_pp": off.get("pp"), "perfect_pp": perf.get("pp"), "n_candidates": n_cand}
        if n_cand < C.MIN_CANDIDATES or not off["n_trades"] or not perf["n_trades"]:
            e["result"] = "INCONCLUSIVE"
            status = "INCONCLUSIVE" if status == "PASS" else status
        else:
            e["perfect_positive"] = e["perfect_net5"] > 0
            e["perfect_beats_off"] = e["perfect_net5"] > e["off_net5"]
            e["result"] = "PASS" if e["perfect_positive"] and e["perfect_beats_off"] else "FAIL"
            if e["result"] == "FAIL":
                status = "FAIL"
        e["gap_perfect_minus_off"] = (None if e["perfect_net5"] is None or e["off_net5"] is None
                                      else round(e["perfect_net5"] - e["off_net5"], 3))
        per[era] = e
    return {"gate": status, "per_era": per}


def main(argv=None) -> int:
    rc = C.refuse_unless_registered([CELLS, CENSUS])
    if rc:
        return rc
    cells = json.loads(CELLS.read_text())
    instrument = json.loads(C.INSTRUMENT.read_text()) if C.INSTRUMENT.exists() else {}
    bad = refusals(cells, instrument)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 5
    doc = decide(cells, json.loads(CENSUS.read_text()))
    C.write_json(OUT, doc)
    print(f"GATE: {doc['gate']}")
    for era, e in doc["per_era"].items():
        print(f"  {era:5s} {e['result']:12s} off {e['off_net5']} ({e['off_trades']} tr, {e['off_per_trade']}/tr)  "
              f"perfect {e['perfect_net5']} ({e['perfect_trades']} tr, {e['perfect_per_trade']}/tr)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
