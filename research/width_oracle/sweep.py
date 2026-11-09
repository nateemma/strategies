"""044 T011: run arms' plans through evaluation/run_folds.py, one at a time.

    (from the repo root, with ~/.freqtrade_env sourced)
    PYTHONPATH=user_data/strategies:user_data/strategies/evaluation .venv/bin/python -m \
        research.width_oracle.sweep --arms census | off,perfect | ladder | replay

A plan counts as done only when run_folds prints DONE n/n with n = its fold count (043 trap: an exchange
outage makes every backtest exit rc 2 while run_folds still exits 0 with "DONE 0/15").
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

from research.leak_oracle.sweep import wait_idle
from research.width_oracle import common as C

LOG = C.HERE / "sweep_log.jsonl"


def resolve(spec: str) -> list[str]:
    names = sorted(p.name[len("plan_wx_"):-len(".json")] for p in C.PLANS.glob("plan_wx_*.json"))
    tags = sorted({n[:-3] if n.endswith("_e0") else n for n in names})
    if spec == "ladder":
        return [t for t in tags if t.startswith(("flip_", "mag_"))]
    out = spec.split(",")
    unknown = [t for t in out if t not in tags]
    if unknown:
        raise SystemExit(f"REFUSED: no plans for {unknown} (run research.width_oracle.generate)")
    return out


def complete(line: str, n_folds: int) -> bool:
    m = re.search(r"DONE (\d+)/(\d+)", line)
    return bool(m) and int(m.group(1)) == int(m.group(2)) == n_folds


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    todo = resolve(a.arms)
    if "replay" in todo and not C.REPLAY_FILE.exists():
        print(f"REFUSED: replay arm needs {C.REPLAY_FILE}")
        return 2
    failed = []
    for tag in todo:
        for plan in (C.PLANS / f"plan_wx_{tag}.json", C.PLANS / f"plan_wx_{tag}_e0.json"):
            n = len(json.loads(plan.read_text())["folds"])
            cmd = [sys.executable, str(C.STRAT / "evaluation" / "run_folds.py"), "--plan", str(plan), "--seed", "1"]
            if a.dry_run:
                print(" ".join(cmd))
                continue
            wait_idle()
            t0 = time.time()
            r = subprocess.run(cmd, cwd=str(C.ROOT), capture_output=True, text=True)
            last = next((ln for ln in reversed((r.stdout + r.stderr).splitlines())
                         if ln.lstrip("[0123456789:] ").startswith(("DONE", "REFUSED", "ABORT"))), "")
            ok = r.returncode == 0 and complete(last, n)
            rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "arm": tag, "plan": plan.name,
                   "returncode": r.returncode, "complete": ok, "elapsed_min": round((time.time() - t0) / 60, 2),
                   "last": last}
            with LOG.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            if not ok:
                failed.append(plan.name)
                print(r.stdout[-2000:], r.stderr[-2000:], sep="\n")
    if failed:
        print(f"FAILED (incomplete) plans: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
