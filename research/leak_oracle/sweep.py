"""043 T022: run arms' plans through evaluation/run_folds.py, one at a time.

    (from the repo root, with ~/.freqtrade_env sourced)
    PYTHONPATH=user_data/strategies:user_data/strategies/evaluation .venv/bin/python -m \
        research.leak_oracle.sweep --arms off,perfect | all [--dry-run]

Before each plan it waits until no other `freqtrade backtesting`, `lookahead-analysis` or
`run_folds.py` process is running (the live `freqtrade trade` dry-runs are ignored). It logs each plan
to sweep_log.jsonl. `all` means every arm except replay_logistic, which needs predictors' file first.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone

from research.leak_oracle import common as C
from research.leak_oracle.generate import arms

LOG = C.HERE / f"sweep_log{C.SFX}.jsonl"
BUSY = ("freqtrade backtesting", "lookahead-analysis", "run_folds.py")


def busy() -> list[str]:
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    return [ln.strip() for ln in out.splitlines()
            if any(b in ln for b in BUSY) and "leak_oracle.sweep" not in ln and "grep" not in ln]


def wait_idle(poll: float = 30.0) -> None:
    while (b := busy()):
        print(f"waiting: {len(b)} other job(s): {b[0][:100]}", flush=True)
        time.sleep(poll)


def resolve(spec: str, all_arms: dict) -> list[str]:
    if spec == "all":
        return [t for t in all_arms if t != "replay_logistic"]
    out = []
    for t in spec.split(","):
        if t.endswith("_s*"):
            out += [a for a in all_arms if a.startswith(t[:-1])]
        elif t in all_arms:
            out.append(t)
        else:
            raise SystemExit(f"unknown arm {t!r}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    calib = json.loads(C.CALIBRATION.read_text()) if C.CALIBRATION.exists() else None
    all_arms = arms(C.prereg(), calib)
    todo = resolve(a.arms, all_arms)
    if "replay_logistic" in todo and not C.REPLAY_FILE.exists():
        print(f"REFUSED: replay arm needs {C.REPLAY_FILE} (run research.leak_oracle.predictors)")
        return 2
    rc_any = 0
    for tag in todo:
        for plan in (C.PLANS / f"plan_lo{C.SFX}_{tag}.json", C.PLANS / f"plan_lo{C.SFX}_{tag}_e0.json"):
            if not plan.exists():
                print(f"REFUSED: {plan} missing (run research.leak_oracle.generate)")
                return 2
            cmd = [sys.executable, str(C.STRAT / "evaluation" / "run_folds.py"), "--plan", str(plan), "--seed", "1"]
            if a.dry_run:
                print(" ".join(cmd))
                continue
            wait_idle()
            t0 = time.time()
            r = subprocess.run(cmd, cwd=str(C.ROOT), capture_output=True, text=True)
            # run_folds' _log prefixes "[HH:MM:SS] "; REFUSED/ABORT lines are printed bare
            ok_line = next((ln for ln in reversed((r.stdout + r.stderr).splitlines())
                            if ln.lstrip("[0123456789:] ").startswith(("DONE", "REFUSED", "ABORT"))), "")
            done = ok_line.lstrip("[0123456789:] ").startswith("DONE")
            rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "arm": tag, "plan": plan.name,
                   "returncode": r.returncode, "elapsed_min": round((time.time() - t0) / 60, 2), "last": ok_line}
            with LOG.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            if r.returncode != 0 or not done:
                rc_any = 1
                print(r.stdout[-2000:], r.stderr[-2000:], sep="\n")
    return rc_any


if __name__ == "__main__":
    sys.exit(main())
