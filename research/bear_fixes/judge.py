"""052: instrument checks (no P&L), then the pre-registered verdict -> instrument.json, verdict.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear_fixes.judge
"""
from __future__ import annotations

import json
import sys
from collections import Counter

import pandas as pd

from research.bear_fixes import common as C

B25 = (pd.Timestamp("2025-10-06", tz="UTC"), pd.Timestamp("2026-07-01", tz="UTC"))


def _pool(run_id: str) -> dict:
    from evaluation.pool import pool

    return pool(C.plan(run_id))


def _trades(run_id: str) -> pd.DataFrame:
    p = _pool(run_id)
    df = pd.DataFrame(p["trades"])
    df.attrs["missing"] = p["folds_missing"]
    return df


def _rec(run_id: str, f: str) -> dict:
    return json.loads((C.ARMS_DIR / f"{run_id}_{f}_{f.upper()}.json").read_text())


def _key(df):
    return df["pair"].astype(str) + "|" + pd.to_datetime(df["open_date"], utc=True).astype(str)


def instrument() -> dict:
    out, ok = {}, True
    for arm, ctl, folds in (("bf_neutral", "w_free", ("f00", "f08")), ("bf_neutral_y22", "w_free_y22", ("f00",))):
        ta, tc = _trades(arm), _trades(ctl)
        for f in folds:
            ra, rc = _rec(arm, f), _rec(ctl, f)
            pa = float(ta.loc[ta.fold_id == f, "profit_abs"].sum())
            pc = float(tc.loc[tc.fold_id == f, "profit_abs"].sum())
            same = ra["trades_hash"] == rc["trades_hash"] and abs(pa - pc) < 1e-6
            out[f"i_{arm}_{f}"] = {"hash": [ra["trades_hash"], rc["trades_hash"]], "ok": bool(same)}
            ok &= bool(same)

    def lock_fills(df):
        r = df["exit_reason"].astype(str).str.strip()
        return int((r.isin(["stop_loss", "trailing_stop_loss"]) & df["profit_ratio"].between(-0.001, 0.004)).sum())
    lk = pd.concat([_trades("bf_lock"), _trades("bf_lock_y22")])
    ck = pd.concat([_trades("w_free"), _trades("w_free_y22")])
    out["ii_lock_live"] = {"arm_fills": lock_fills(lk), "control_fills": lock_fills(ck)}
    out["ii_lock_live"]["ok"] = out["ii_lock_live"]["arm_fills"] >= 20
    cp = pd.concat([_trades("bf_cap"), _trades("bf_cap_y22")])
    gone = 0
    for ctl, arm in (("w_free", "bf_cap"), ("w_free_y22", "bf_cap_y22")):
        tc, ta = _trades(ctl), _trades(arm)
        for f, g in tc.groupby("fold_id"):
            gone += bool(set(_key(g)) - set(_key(ta[ta.fold_id == f])))
    out["iii_cap_live"] = {"arm_trades": int(len(cp)), "control_trades": int(len(ck)), "folds_with_missing_entries": gone,
                           "ok": bool(len(cp) < len(ck) and gone >= 3)}
    out["ok"] = bool(ok and out["ii_lock_live"]["ok"] and out["iii_cap_live"]["ok"])
    return out


def e0(arm: str) -> dict:
    a, c = _pool(arm), _pool("w_free_y22")
    if a["folds_missing"] or c["folds_missing"]:
        return {"delta_pp": None, "missing": a["folds_missing"] + c["folds_missing"]}
    pa = sum(f["return_pct"] or 0.0 for f in a["per_fold"])
    pc = sum(f["return_pct"] or 0.0 for f in c["per_fold"])
    return {"arm_pp": round(pa, 4), "w_free_y22_pp": round(pc, 4), "delta_pp": round(pa - pc, 4),
            "trades": [a["n_trades_pooled"], c["n_trades_pooled"]]}


def b25(arm: str) -> dict:
    out = {}
    for r in (arm, "w_free"):
        t = _trades(r)
        od = pd.to_datetime(t["open_date"], utc=True)
        out[r] = round(float(t.loc[(od >= B25[0]) & (od < B25[1]), "profit_abs"].sum()), 2)
    out["delta_usdt"] = round(out[arm] - out["w_free"], 2)
    return out


def decide(main: dict, e0d) -> dict:
    if main["verdict"] == "INCONCLUSIVE":
        return {"verdict": "INCONCLUSIVE", "why": ["judge_one inconclusive"]}
    why = []
    if main["verdict"] != "PASS":
        why.append(f"judge_one {main['verdict']}: {main.get('failed')}")
    if main["paired"]["verdict"] != "IMPROVED":
        why.append(f"paired {main['paired']['verdict']}")
    if e0d is None or e0d < 0:
        why.append(f"E0 delta {e0d}")
    if why:
        return {"verdict": "FAIL", "why": why}
    if min(main["early_gain_pp"], main["late_gain_pp"]) < 1.0 or e0d < 1.0:
        return {"verdict": "INCONCLUSIVE", "why": ["a half gain < 1 pp or E0 delta < 1 pp"]}
    return {"verdict": "PASS", "why": []}


def main() -> int:
    from research.nnnc_switches.judge import judge_one

    bad = C.refusals()
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    ins = instrument()
    C.write_json(C.INSTRUMENT, ins)
    out = {"rule_commit": C._git("log", "-1", "--format=%H", "--", str(C.PREREG.relative_to(C.STRAT))),
           "instrument_ok": ins["ok"]}
    if not ins["ok"]:
        out["verdict"] = "INSTRUMENT_FAILED"
        C.write_json(C.VERDICT, out)
        print("INSTRUMENT_FAILED", {k: v.get("ok") for k, v in ins.items() if isinstance(v, dict)})
        return 1
    pr = json.loads(C.PREREG.read_text())
    pr["min_control_trades"] = pr["rule"]["min_control_trades"]
    for fix, arm in (("A_profit_lock", "bf_lock"), ("B_cascade_cap", "bf_cap")):
        m = judge_one(pr, arm, "w_free")
        e = e0(arm + "_y22")
        ex = {r: dict(Counter(_trades(r)["exit_reason"].astype(str).str.strip())) for r in (arm, "w_free")}
        out[fix] = {**decide(m, e["delta_pp"]), "judge_one": m, "e0": e, "b25": b25(arm), "exit_mix": ex}
    C.write_json(C.VERDICT, out)
    print({k: (v["verdict"], v["why"]) for k, v in out.items() if isinstance(v, dict) and "verdict" in v})
    return 0


if __name__ == "__main__":
    sys.exit(main())
