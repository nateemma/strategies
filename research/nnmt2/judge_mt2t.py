"""041 MT2T standalone verdict (research/nnmt2/mt2t/preregistration.json). Refuses if the pre-registration is
uncommitted or any mt2tr record predates its commit. Writes research/nnmt2/mt2t/verdicts.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.judge_mt2t
"""
from __future__ import annotations

import json
import subprocess

from research.nnmt2.pick_mt2t import HERE, STRAT

PR = HERE / "preregistration.json"


def refusals(pr: dict) -> list[str]:
    from research.nnnc_switches.judge import _rec_path

    git = lambda *a: subprocess.run(["git", "-C", str(STRAT), *a], capture_output=True, text=True).stdout.strip()
    rel = PR.relative_to(STRAT)
    if git("status", "--porcelain", "--", str(rel)):
        return [f"{rel} has uncommitted changes"]
    ts = git("log", "-1", "--format=%ct", "--", str(rel))
    if not ts:
        return [f"{rel} is not committed"]
    inst = json.loads((HERE / "instrument.json").read_text()) if (HERE / "instrument.json").exists() else {}
    out = [] if inst.get("pass") else ["instrument did not pass (INCONCLUSIVE, no P&L read)"]
    return out + [f"record older than the pre-registration commit: {p.name}" for f in pr["folds"]
                  if (p := _rec_path("mt2tr", f)).is_file() and p.stat().st_mtime <= float(ts)]


def _descriptive(judge_one, pr: dict, ctl: str) -> dict:
    """judge_one(mt2tr, ctl), or a note when ctl has no trades to pair with (mt2t at the inherited 0.80)."""
    try:
        return judge_one(pr, "mt2tr", ctl)
    except IndexError:
        return {"note": f"{ctl} has no trades on any fold; nothing to compare"}


def main(argv=None) -> int:
    from research.nnnc_switches.judge import judge_one

    pr = json.loads(PR.read_text())
    bad = refusals(pr)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    bar = judge_one(pr, "mt2tr", "mt2b")
    v = bar["verdict"]
    if v == "PASS" and min(bar["early_gain_pp"], bar["late_gain_pp"]) < pr["small_margin_pp"]:
        v = "INCONCLUSIVE"
    res = {"label": pr["label"], "decision": {"decision": "PASS (PROVISIONAL)" if v == "PASS" else v,
                                              "reason": f"judge_one vs mt2b {bar['verdict']}"},
           "vs_mt2b": bar,
           "descriptive": {c: _descriptive(judge_one, pr, c) for c in ("mt_lr_ri_g24", "mt2d", "mt2t")}}
    (HERE / "verdicts.json").write_text(json.dumps(res, indent=1, default=str))
    for k, r in [("mt2b", bar), *res["descriptive"].items()]:
        if "note" in r:
            print(f"vs {k}: {r['note']}")
            continue
        print(f"vs {k}: {r['verdict']} arm {r['arm_pp']:.2f} ctl {r['ctl_pp']:.2f} early {r['early_gain_pp']:+.2f} "
              f"late {r['late_gain_pp']:+.2f} paired {r['paired']['verdict']} p {r['paired']['p']}")
    print("decision:", res["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
