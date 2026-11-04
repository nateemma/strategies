"""bear2022 A/B (ab_preregistration.json): mt2b trained with (control) vs without (mt2bn22) 2022.

    check  every fold's training log shows the exclusion live (dropped > 0) and all 15 arm records exist -> ab_check.json
    judge  judge_one both ways -> the pre-registered decision; descriptive per-fold table, down-market folds
           (equal-weight buy-and-hold < 0 over the test window), max drawdown, %/yr -> ab_verdicts.json

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear2022.ab check|judge
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PR = HERE / "ab_preregistration.json"
ARM, CTL = "mt2bn22", "mt2b"
YEARS = {"all": 1345 / 365.25, "early": 720 / 365.25, "late": 625 / 365.25}


def _rec(tag: str, fid: str) -> dict:
    return json.loads((STRAT / "regime" / "arms" / f"{tag}_{fid}_{fid.upper()}.json").read_text())


def check() -> int:
    pr = json.loads(PR.read_text())
    plan = json.loads((STRAT / "evaluation" / "folds" / "plan_mt2bn22.json").read_text())
    out, ok = {}, True
    for f in plan["folds"]:
        log = Path(f"/tmp/wf_train_{f['strategy_class']}.log")
        m = re.findall(r"train exclude .*?: dropped (\d+) of (\d+) rows", log.read_text()) if log.is_file() else []
        rec = (STRAT / "regime" / "arms" / f"{f['arm_tag']}_{f['fold_id'].upper()}.json")
        r = {"dropped": int(m[-1][0]) if m else None, "rows": int(m[-1][1]) if m else None, "record": rec.is_file(),
             "n_trades": json.loads(rec.read_text()).get("n_trades") if rec.is_file() else None}
        r["pass"] = bool(m and r["dropped"] > 0 and r["record"] and r["n_trades"])
        ok &= r["pass"]
        out[f["fold_id"]] = r
        print(f["fold_id"], r)
    out["pass"] = bool(ok and len(out) == len(pr["folds"]))
    (HERE / "ab_check.json").write_text(json.dumps(out, indent=1))
    print("instrument pass:", out["pass"])
    return 0


def _down_folds(plan: dict) -> dict:
    from research.indicator_screen import harvest as H

    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    closes = {p: H.read_cache(p, ["close"]).assign(date=lambda d: pd.to_datetime(d["date"], utc=True)).set_index("date")["close"]
              for p in pairs}
    bh = {}
    for f in plan["folds"]:
        a, b = pd.Timestamp(f["test_start"], tz="UTC"), pd.Timestamp(f["test_end"], tz="UTC")
        r = [c[(c.index >= a) & (c.index < b)] for c in closes.values()]
        r = [s.iloc[-1] / s.iloc[0] - 1 for s in r if len(s) > 1 and s.iloc[0] > 0]
        bh[f["fold_id"]] = round(100 * sum(r) / len(r), 2)
    return bh


def judge() -> int:
    from research.nnnc_switches.judge import _rec_path, judge_one

    rel = PR.relative_to(STRAT)
    git = lambda *a: subprocess.run(["git", "-C", str(STRAT), *a], capture_output=True, text=True).stdout.strip()
    ts = git("log", "-1", "--format=%ct", "--", str(rel))
    chk = json.loads((HERE / "ab_check.json").read_text()) if (HERE / "ab_check.json").is_file() else {}
    pr = json.loads(PR.read_text())
    bad = (["pre-registration uncommitted"] if git("status", "--porcelain", "--", str(rel)) or not ts else []) \
        + ([] if chk.get("pass") else ["instrument did not pass (INCONCLUSIVE, no P&L read)"])
    if not bad:
        bad = [f"record older than the pre-registration: {p.name}" for f in pr["folds"]
               if (p := _rec_path(ARM, f)).is_file() and p.stat().st_mtime <= float(ts)]
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    m = pr["small_margin_pp"]
    hurts, helps = judge_one(pr, ARM, CTL), judge_one(pr, CTL, ARM)
    clear = lambda r: r["verdict"] == "PASS" and min(r["early_gain_pp"], r["late_gain_pp"]) >= m
    decision = "2022 HURTS" if clear(hurts) else "2022 HELPS" if clear(helps) else "NO CLEAR EFFECT"
    plan = json.loads((STRAT / "evaluation" / "folds" / "plan_mt2b.json").read_text())
    bh = _down_folds(plan)
    rows = {f: {"buy_hold_ew_pct": bh[f], **{t: {"pnl": _rec(t, f)["wallet_profit_pct"], "max_dd": _rec(t, f)["max_drawdown_pct"],
                                                  "trades": _rec(t, f)["n_trades"]} for t in (CTL, ARM)}} for f in pr["folds"]}
    down = [f for f in pr["folds"] if bh[f] < 0]
    desc = {}
    for t in (CTL, ARM):
        v = {f: rows[f][t]["pnl"] for f in pr["folds"]}
        desc[t] = {"pp": round(sum(v.values()), 2),
                   "pct_per_yr": {h: round(sum(v[f] for f in (pr["folds"] if h == "all" else pr[h])) / y, 2) for h, y in YEARS.items()},
                   "down_folds_pp": round(sum(v[f] for f in down), 2), "worst_fold": min(v, key=v.get),
                   "worst_fold_pp": round(min(v.values()), 2), "max_dd_worst": round(max(rows[f][t]["max_dd"] for f in pr["folds"]), 2)}
    out = {"label": pr["label"], "decision": decision, f"{ARM} vs {CTL}": hurts, f"{CTL} vs {ARM}": helps,
           "descriptive": {"down_folds": down, **desc, "per_fold": rows}}
    (HERE / "ab_verdicts.json").write_text(json.dumps(out, indent=1, default=str))
    for k in (f"{ARM} vs {CTL}", f"{CTL} vs {ARM}"):
        r = out[k]
        print(f"{k}: {r['verdict']} arm {r['arm_pp']:.2f} ctl {r['ctl_pp']:.2f} early {r['early_gain_pp']:+.2f} "
              f"late {r['late_gain_pp']:+.2f} paired {r['paired']['verdict']} p {r['paired']['p']}")
    print("down-market folds", down, {t: desc[t]["down_folds_pp"] for t in desc})
    print(json.dumps({t: {k: v for k, v in desc[t].items()} for t in desc}, indent=1))
    print("per fold (bh, mt2b, mt2bn22):", {f: (r["buy_hold_ew_pct"], round(r[CTL]["pnl"], 2), round(r[ARM]["pnl"], 2)) for f, r in rows.items()})
    print({"decision": decision})
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]
    raise SystemExit({"check": check, "judge": judge}[sys.argv[1]]())
