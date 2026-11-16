"""056l verdict (preregistration_rtilt.json): ATR filter x R' tilt vs ATR filter x ten hash tilts.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.atr_sizer.judge_rtilt
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.atr_sizer.build import HERE, RUNS_R150
from research.atr_sizer.judge import trades
from research.atr_sizer.judge_b150 import logged
from research.atr_sizer.judge_filter import cap_time
from research.zlema_target import innov as I

OUT = HERE / "verdict_rtilt.json"
PLACEBOS = [r for r in RUNS_R150 if r.startswith("rtp")]


def audit(arms: dict) -> dict:
    x = arms["rt_b150"].assign(current_time=pd.to_datetime(arms["rt_b150"].open_date, utc=True))
    x = x.merge(logged("rt_b150")[["pair", "current_time", "w_atr", "r_hi"]], on=["pair", "current_time"], how="left")
    tab = pd.read_feather(HERE / "results" / "r_table.feather", columns=["pair", "date", "fold_id", "hi"])
    tab["date"] = pd.to_datetime(tab["date"], utc=True)
    x["date"] = x.current_time - pd.Timedelta(minutes=15)
    x = x.merge(tab, on=["pair", "date", "fold_id"], how="left")
    k = ["fold_id", "pair", "open_date", "close_date"]
    a, f = (set(map(tuple, arms[r][k].astype(str).to_numpy())) for r in ("rt_b150", "atrf_b150"))
    return {"executed": int(len(x)), "w_atr_not_1": int((x.w_atr != 1).sum()),
            "r_flag_agreement": round(float((x.r_hi.astype(object) == x.hi.astype(object)).mean()), 4),
            "path_overlap_vs_atrf": round(len(a & f) / max(len(a | f), 1), 4)}


def main() -> int:
    arms = {r: trades(r) for r in ["atrf_b150", *RUNS_R150]}
    au = audit(arms)
    refused = au["w_atr_not_1"] > 0 or au["r_flag_agreement"] < 0.99 or au["path_overlap_vs_atrf"] < 0.99
    doc, conds = {"audit": au, "eras": {}}, []
    for era in ("early", "late"):
        e = {k: v[v.era == era] for k, v in arms.items()}
        days = sorted(set().union(*[set(v.day) for v in e.values()]))
        daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in e.items()}
        diff = daily["rt_b150"] - np.mean([daily[p] for p in PLACEBOS], axis=0)
        pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
        ci = I.ci(diff[pick].sum(axis=1))
        net = {k: round(float(v.net5.sum()), 2) for k, v in e.items()}
        pls = np.array([net[p] for p in PLACEBOS])
        res = {"n": {k: int(len(v)) for k, v in e.items()}, "net5": net,
               "net15": {k: round(float(v.net15.sum()), 2) for k, v in e.items()},
               "net5_per_10k_stake_hours": {k: round(net[k] / cap_time(v) * 1e4, 4) for k, v in e.items()},
               "placebo_net5_mean": round(float(pls.mean()), 2), "placebo_net5_sd": round(float(pls.std(ddof=1)), 2),
               "rt_rank_among_placebos": int((pls >= net["rt_b150"]).sum()) + 1,
               "rt_minus_placebo_mean": round(float(diff.sum()), 2), "rt_minus_placebo_mean_ci": ci,
               "per_fold_rt_minus_atrf": {f: round(float(e["rt_b150"][e["rt_b150"].fold_id == f].net5.sum()
                                                         - e["atrf_b150"][e["atrf_b150"].fold_id == f].net5.sum()), 2)
                                          for f in sorted(e["rt_b150"].fold_id.unique())}}
        conds.append(ci[0] > 0)
        doc["eras"][era] = res
        print(era, json.dumps({k: res[k] for k in ("net5", "placebo_net5_mean", "placebo_net5_sd", "rt_rank_among_placebos",
                                                    "rt_minus_placebo_mean_ci", "per_fold_rt_minus_atrf")}))
    doc["verdict"] = "REFUSED_AUDIT" if refused else ("PASS" if all(conds) else "FAIL")
    doc["conditions"] = {"early": bool(conds[0]), "late": bool(conds[1])}
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print("audit", json.dumps(au))
    print("verdict", doc["verdict"], doc["conditions"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
