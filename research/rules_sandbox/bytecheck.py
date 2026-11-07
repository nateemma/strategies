"""Byte-identical regression (042 FR-007, SC-002; PROMOTION.md): re-run existing arms and compare `trades_hash` with their
records. One backtest at a time, under `sc042_bytecheck_*` tags, so the original records stay as they are.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.rules_sandbox.bytecheck [--plans cs_aro,mt2b] [--folds f00,f01]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
ROOT = STRAT.parents[1]
ARMS = STRAT / "regime" / "arms"
OUT = HERE / "bytecheck.json"
EVAL = ['PYTHONPATH=user_data/strategies:user_data/strategies/evaluation', 'FT_MODEL_EVAL_STRICT=1', ".venv/bin/python", "-m", "regime.run_arm"]


def _hash(tag: str, fold: str) -> str | None:
    p = ARMS / f"{tag}_{fold.upper()}.json"
    return json.loads(p.read_text()).get("trades_hash") if p.is_file() else None


def run_fold(plan: dict, f: dict, tag: str) -> int:
    start, end = f["test_timerange"].split("-")
    args = [*EVAL, "--strategy", f["strategy_class"], "--timerange", f"{start}-{end}", "--label", f["fold_id"].upper(),
            "--tag", tag, "--config", plan["config"]]
    # fold classes get reused, so the fold's .json can hold a later plan's threshold; pass this plan's own
    thr = plan.get("thresholds")
    if isinstance(thr, dict) and thr.get(f["fold_id"]) is not None:
        args += ["--threshold", str(thr[f["fold_id"]])]
    cmd = " ".join(args)
    return subprocess.run(["zsh", "-ic", f"cd {ROOT} && {cmd} > /dev/null 2>&1"], check=False).returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", default="cs_aro,mt2b")
    ap.add_argument("--folds")
    a = ap.parse_args(argv)
    only = set(a.folds.split(",")) if a.folds else None
    out = json.loads(OUT.read_text()) if OUT.is_file() else {}
    for name in a.plans.split(","):
        plan = json.loads((STRAT / "evaluation" / "folds" / f"plan_{name}.json").read_text())
        res = out.setdefault(name, {})
        for f in plan["folds"]:
            fid = f["fold_id"]
            if (only and fid not in only) or res.get(fid, {}).get("identical"):
                continue
            tag = f"sc042_bytecheck_{f['arm_tag']}"
            rc = run_fold(plan, f, tag)
            new, old = _hash(tag, fid), _hash(f["arm_tag"], fid)
            res[fid] = {"returncode": rc, "new": new, "record": old, "identical": bool(new) and new == old}
            OUT.write_text(json.dumps(out, indent=1) + "\n")
            print(name, fid, res[fid], flush=True)
    bad = [(n, f) for n, r in out.items() for f, v in r.items() if not v["identical"]]
    print("identical", sum(len(r) for r in out.values()) - len(bad), "of", sum(len(r) for r in out.values()), "; differ:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
