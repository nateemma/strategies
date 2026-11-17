"""057g verdict (preregistration_confirm.json): 2nd-bar-confirmed q90 entry vs the first-bar q90 entry (057e A) and
ten confirmed-gbb placebos, per era; f15 reported.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.entry_q90.judge_confirm
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from research.atr_sizer import judge_f15 as F
from research.atr_sizer.judge import trades
from research.entry_q90 import judge as J
from research.entry_q90.arms import CUTS, RUNS_C

HERE = Path(__file__).resolve().parent
OUT = HERE / "verdict_confirm.json"
PCC = [r for r in RUNS_C if r.startswith("pcc")]
SHARE = 0.2134


def main() -> int:
    sys.path.append(str(Path(__file__).resolve().parents[2] / "NNNC"))
    from _burst_sizer import placebo_u

    arms = {r: trades(r) for r in ["q90_b150", *RUNS_C]}
    sig = J.signal_frame().sort_values(["pair", "date"]).reset_index(drop=True)
    tr_of = {f["fold_id"]: f["train_timerange"] for f in json.loads((J.FOLDS / "plan_q90c_b150.json").read_text())["folds"]}
    sig["gbb"] = sig["gbb"].fillna(False).astype(bool)
    sig["cut"] = sig.fold_id.map(lambda f: CUTS.get(tr_of.get(f)) if f in tr_of else np.nan)
    sig["R"] = sig.gbb & (sig.pred__predict_gain >= sig.cut - 1e-9)
    g = sig.groupby("pair")
    contiguous = (sig.date - g.date.shift(1)) == J.BAR
    sig["R_prev"] = g.R.shift(1, fill_value=False) & contiguous
    sig["gbb_prev"] = g.gbb.shift(1, fill_value=False) & contiguous

    def merged(r):
        return arms[r].assign(date=pd.to_datetime(arms[r].open_date, utc=True) - J.BAR).merge(
            sig[["date", "pair", "R", "R_prev", "gbb", "gbb_prev"]], on=["date", "pair"], how="left")

    x = merged("q90c_b150")
    rule = float((x.R.fillna(False) & x.R_prev.fillna(False)).mean())
    pl = []
    for r in PCC:
        z = merged(r)
        seed = 840 + int(r[3:5])
        ts = ((z.date - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
        u = np.array([placebo_u(p, np.array([t]), seed)[0] for p, t in zip(z.pair, ts, strict=True)])
        pl.append(float((z.gbb.fillna(False) & z.gbb_prev.fillna(False) & (u < SHARE)).mean()))
    au = {"q90c_entry_rule_share": round(rule, 4), "placebo_entry_rule_share_min": round(min(pl), 4),
          "note": "signal frames span the test windows only, so a signal on a fold's first bar has no previous bar here"}
    refused = rule < 0.99 or min(pl) < 0.99
    doc = {"audit": au, "eras": {e: J.era_test(arms, e, "q90c_b150", "q90_b150", PCC) for e in ("early", "late")}}
    doc["verdict"] = "REFUSED_AUDIT" if refused else (
        "PASS" if all(doc["eras"][e]["a"] and doc["eras"][e]["b"] for e in ("early", "late")) else "FAIL")
    f = {r: F.trades(r) for r in ("ctl15", "q9015", "q90c15")}
    doc["f15_reported"] = {r: {"n": len(t), "net5": round(float(t.net5.sum()), 2)} for r, t in f.items()}
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    for e in ("early", "late"):
        print(e, json.dumps({k: v for k, v in doc["eras"][e].items() if k != "placebo_net5"}))
    print("f15", doc["f15_reported"]); print("audit", json.dumps(au)); print("verdict", doc["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
