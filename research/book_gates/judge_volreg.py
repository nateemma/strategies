"""056q arm verdict (preregistration_volreg_arm.json): bb_width filter + volreg gate vs bb_width alone and ten
bb_width + random-hash filters, at stake 150, per era; f15 reported.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.book_gates.judge_volreg
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.atr_sizer import judge_f15 as F
from research.atr_sizer.bbw import bb_width
from research.atr_sizer.build import HERE as ATR
from research.atr_sizer.judge import trades
from research.atr_sizer.judge_b150 import with_w
from research.atr_sizer.judge_filter import cap_time
from research.book_gates.arms_volreg import C1, RUNS
from research.book_gates.screen_volreg import HERE, volreg
from research.zlema_target import innov as I
from research.zlema_target.build import FOLDS

OUT = HERE / "verdict_volreg_arm.json"
PLACEBOS = [r for r in RUNS if r.startswith("plv")]
KEY = ["pair", "open_date", "close_date", "profit_abs"]


def audit(arms: dict, vr: pd.Series) -> dict:
    cuts = json.loads((ATR / "bw_cuts.json").read_text())
    tr_of = {f["fold_id"]: f["train_timerange"] for f in json.loads((FOLDS / "plan_bwv_b150.json").read_text())["folds"]}
    x = with_w(arms["bwv_b150"], "bwv_b150")
    sig = x.current_time - pd.Timedelta(minutes=15)
    bw = np.full(len(x), np.nan)
    for pair, idx in x.groupby("pair").indices.items():
        bw[idx] = bb_width(pair).reindex(pd.DatetimeIndex(sig.iloc[idx])).to_numpy()
    v = vr.reindex(pd.DatetimeIndex(sig), method="ffill").to_numpy()
    want = np.where((bw > x.fold_id.map(tr_of).map(cuts).astype(float).to_numpy()) & ~(v < C1), 1.0, 0.0)
    zero = int((x.w == 0).sum()) + sum(int((with_w(arms[p], p).w == 0).sum()) for p in PLACEBOS)
    a = arms["nul_b150"][KEY].reset_index(drop=True)
    b = arms["bwf_b150"][arms["bwf_b150"].fold_id == "f08"][KEY].reset_index(drop=True)
    null_ok = len(a) == len(b) and bool((a.astype(str).to_numpy() == b.astype(str).to_numpy()).all())
    return {"null_identical_f08": null_ok, "null_n": len(a), "bwf_f08_n": len(b), "executed_with_zero_weight": zero,
            "unlogged_bwv": int(x.w.isna().sum()), "flag_agreement_executed": round(float((x.w.to_numpy() == want).mean()), 4)}


def main() -> int:
    vr = volreg()
    arms = {r: trades(r) for r in ["bwf_b150", *RUNS]}
    au = audit(arms, vr)
    refused = (not au["null_identical_f08"]) or au["executed_with_zero_weight"] > 0 or au["flag_agreement_executed"] < 0.99
    arms.pop("nul_b150")
    doc, conds = {"audit": au, "eras": {}}, []
    for era in ("early", "late"):
        e = {k: v[v.era == era] for k, v in arms.items()}
        days = sorted(set().union(*[set(v.day) for v in e.values()]))
        daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in e.items()}
        pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
        diff = daily["bwv_b150"] - np.mean([daily[p] for p in PLACEBOS], axis=0)
        ci = I.ci(diff[pick].sum(axis=1))
        h2h = daily["bwv_b150"] - daily["bwf_b150"]
        net = {k: round(float(v.net5.sum()), 2) for k, v in e.items()}
        pls = np.array([net[p] for p in PLACEBOS])
        n = {k: int(len(v)) for k, v in e.items()}
        res = {"n": {k: n[k] for k in ("bwf_b150", "bwv_b150")}, "placebo_n_mean": float(np.mean([n[p] for p in PLACEBOS])),
               "net5": {k: net[k] for k in ("bwf_b150", "bwv_b150")},
               "net15": {k: round(float(e[k].net15.sum()), 2) for k in ("bwf_b150", "bwv_b150")},
               "net5_per_10k_stake_hours": {k: round(net[k] / cap_time(e[k]) * 1e4, 4) for k in ("bwf_b150", "bwv_b150")},
               "placebo_net5": [net[p] for p in PLACEBOS], "placebo_net5_mean": round(float(pls.mean()), 2),
               "rank_among_placebos": int((pls >= net["bwv_b150"]).sum()) + 1,
               "bwv_minus_placebo_mean": round(float(diff.sum()), 2), "bwv_minus_placebo_mean_ci": ci,
               "bwv_minus_bwf": round(float(h2h.sum()), 2), "bwv_minus_bwf_ci": I.ci(h2h[pick].sum(axis=1)),
               "per_pair_net5": {k: e[k].groupby("pair").net5.sum().round(2).to_dict() for k in ("bwf_b150", "bwv_b150")}}
        conds += [net["bwv_b150"] > net["bwf_b150"], ci[0] > 0]
        doc["eras"][era] = res
        print(era, json.dumps({k: res[k] for k in ("n", "placebo_n_mean", "net5", "placebo_net5_mean", "rank_among_placebos",
                                                    "bwv_minus_placebo_mean_ci", "bwv_minus_bwf", "bwv_minus_bwf_ci")}))
    f = {r: F.trades(r) for r in ("bwf15", "bwv15")}
    doc["f15_reported"] = {r: {"n": len(t), "net5": round(float(t.net5.sum()), 2)} for r, t in f.items()}
    doc["verdict"] = "REFUSED_AUDIT" if refused else ("PASS" if all(conds) else "FAIL")
    doc["conditions"] = dict(zip(["early_a", "early_b", "late_a", "late_b"], [bool(c) for c in conds]))
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print("f15", doc["f15_reported"])
    print("audit", json.dumps(au))
    print("verdict", doc["verdict"], doc["conditions"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
