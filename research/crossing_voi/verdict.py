"""047 T020: INSTRUMENT_FAILED / NO_CANDIDATE / CANDIDATES (labelled) -> verdict.json."""
from __future__ import annotations

import json
import sys

from research.crossing_voi import common as C
from research.leak_oracle.common import _git


def decide(instrument_ok: bool, s1: dict, s2: dict) -> dict:
    if not instrument_ok:
        return {"verdict": "INSTRUMENT_FAILED", "candidates": [], "stopped_at": {}}
    rows2 = s2.get("rows", {})
    cands = [{"event": k, "label": r["label"]} for k, r in rows2.items() if r.get("label") and not r.get("reference")]
    stopped = {}
    for k in s1.get("top20", []):
        if "excluded" in s1["rows"].get(k, {}):
            stopped[k] = "excluded"
        elif not s1["rows"][k]["pass"]:
            stopped[k] = "stage1"
        elif k not in rows2:
            stopped[k] = "stage2_cap"
        else:
            stopped[k] = "candidate" if rows2[k].get("label") else "stage2"
    return {"verdict": "CANDIDATES" if cands else "NO_CANDIDATE", "candidates": cands, "stopped_at": stopped}


def main() -> int:
    rc = C.refuse([C.STAGE1, C.STAGE2])
    if rc:
        return rc
    ins, s1, s2 = C.read(C.INSTRUMENT), C.read(C.STAGE1), C.read(C.STAGE2)
    out = decide(bool(ins.get("ok")), s1, s2)
    out.update(instrument_ok=bool(ins.get("ok")),
               rule_commit=_git("log", "-1", "--format=%H", "--", str(C.PREREG.relative_to(C.STRAT))))
    C.write_json(C.VERDICT, out)
    print(f"VERDICT: {out['verdict']} {out['candidates']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
