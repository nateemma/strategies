"""045 T016: the pre-registered verdict.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.indicator_voi.verdict
"""
from __future__ import annotations

import json
import sys

from research.indicator_voi import common as C
from research.leak_oracle import common as LC

OUT = C.RESULTS / "verdict.json"


def decide(instrument: dict, stage1: dict, stage3: dict) -> dict:
    if not instrument.get("ok"):
        return {"verdict": "INSTRUMENT_FAILED", "candidates": [], "stopped_at": {}}
    cands = sorted(stage3.get("candidates", []))
    stopped = {}
    for c in sorted(set(stage1.get("survivors", [])) | set(stage1.get("top20", []))):
        if c not in stage1.get("survivors", []):
            stopped[c] = "S1"
        else:
            stopped[c] = "CANDIDATE" if c in cands else "S3"
    return {"verdict": "CANDIDATES" if cands else "NO_CANDIDATE", "candidates": cands, "stopped_at": stopped}


def main() -> int:
    paths = [C.INSTRUMENT, C.RESULTS / "stage1.json", C.RESULTS / "stage3.json"]
    rc = C.refuse_unless_registered(paths)
    if rc:
        return rc
    ins, s1, s3 = (json.loads(p.read_text()) if p.exists() else {} for p in paths)
    v = decide(ins, s1, s3)
    v["rule_commit"] = LC._git("log", "-1", "--format=%H", "--", str(C.PREREG.relative_to(C.STRAT)))
    C.write_json(OUT, v)
    print(f"VERDICT: {v['verdict']} {v['candidates']}")
    return 1 if v["verdict"] == "INSTRUMENT_FAILED" else 0


if __name__ == "__main__":
    sys.exit(main())
