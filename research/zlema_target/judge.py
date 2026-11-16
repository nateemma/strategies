"""056 judge (preregistration.json): instrument -> PASS/FAIL per ZLEMA arm. Offline, from the fold records.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.zlema_target.judge
"""
from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd

from research.zlema_oracle import zo
from research.zlema_target.build import ARMS, FOLDS, HERE

PREREG = HERE / "preregistration.json"
CTRL, ZL = "tgt_raw16", ("tgt_zl12_16", "tgt_zl24_16")
CONTEXT = {"nnp_default": "plan_nnp_lstm_ind_default.json", "w_free": "plan_w_free.json"}
DEFAULT_KEY = "07e32383f6647d1f"


def registered() -> float:
    ts = subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(PREREG)], cwd=zo.STRAT,
                        capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", str(PREREG)], cwd=zo.STRAT,
                           capture_output=True, text=True).stdout.strip()
    if not ts or dirty:
        raise SystemExit("REFUSED: preregistration.json is not committed and clean")
    return float(ts)


def plan(rid: str) -> dict:
    return json.loads((FOLDS / f"plan_{rid}.json").read_text())


def per_fold(t: pd.DataFrame, bps: float = 5.0) -> pd.Series:
    return (t.profit_abs.astype(float) - t.stake_amount.astype(float) * 2 * bps / 1e4).groupby(t.fold_id).sum()


def main() -> int:
    ts = registered()
    keys, recs_ok, live = {}, True, {}
    trades = {}
    for rid in ARMS:
        p = plan(rid)
        ks = set()
        for f in p["folds"]:
            path = zo.ARMS_DIR / f"{f['arm_tag']}_{f['fold_id'].upper()}.json"
            r = json.loads(path.read_text())
            recs_ok &= path.stat().st_mtime > ts and r.get("returncode") == 0
            ks.add(r["model_key"]["hash"])
        keys[rid] = sorted(ks)
        trades[rid] = zo._trades(p)
        live[rid] = {"entries_per_fold": trades[rid].groupby("fold_id").size().to_dict(),
                     "both_eras": bool(all((trades[rid].era == e).any() for e in ("early", "late")))}
    flat = [k for v in keys.values() for k in v]
    ins = {"records_post_registration_rc0": bool(recs_ok),
           "keys_distinct": len(flat) == len(set(flat)) and DEFAULT_KEY not in flat,
           "liveness": all(v["both_eras"] for v in live.values())}
    ins["ok"] = all(ins.values())
    doc = {"instrument": {**ins, "keys": keys, "liveness_detail": live}}
    if not ins["ok"]:
        doc["verdict"] = "INSTRUMENT_FAILED"
    else:
        st = {rid: zo._era_stats(t) for rid, t in trades.items()}
        st.update({k: zo._era_stats(zo._trades(json.loads((FOLDS / v).read_text()))) for k, v in CONTEXT.items()})
        fc = per_fold(trades[CTRL])
        arms = {}
        for rid in ZL:
            a = st[rid]
            ok = all(a[e]["net5"] > 0 and a[e]["net5"] > st[CTRL][e]["net5"] for e in ("early", "late"))
            d = per_fold(trades[rid]).sub(fc, fill_value=0)
            arms[rid] = {"verdict": "PASS" if ok else "FAIL",
                         "minus_ctrl_net5": {e: round(a[e]["net5"] - st[CTRL][e]["net5"], 2) for e in ("early", "late")},
                         "minus_ctrl_net15": {e: round(a[e]["net15"] - st[CTRL][e]["net15"], 2) for e in ("early", "late")},
                         "folds_won_vs_ctrl": f"{int((d > 0).sum())}/{len(d)}",
                         "minus_nnp_default_net5": {e: round(a[e]["net5"] - st["nnp_default"][e]["net5"], 2)
                                                    for e in ("early", "late")},
                         "minus_w_free_net5": {e: round(a[e]["net5"] - st["w_free"][e]["net5"], 2)
                                               for e in ("early", "late")}}
        doc.update(stats=st, arms=arms, verdict={k: v["verdict"] for k, v in arms.items()})
    zo.RESULTS.mkdir(exist_ok=True)
    (HERE / "verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: doc[k] for k in ("verdict",)}), json.dumps(doc.get("arms", {}), indent=1))
    if "stats" in doc:
        for k, v in doc["stats"].items():
            print(f"{k:14s} early n{v['early']['n']:5d} net5 {v['early']['net5']:9.2f} | late n{v['late']['n']:5d} "
                  f"net5 {v['late']['net5']:9.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
