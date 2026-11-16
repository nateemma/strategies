"""056o verdict (preregistration_bwf.json): bb_width entry filter at stake 150 vs control and ten random filters.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.atr_sizer.judge_bwf
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.atr_sizer.bbw import bb_width
from research.atr_sizer.build import HERE, RUNS_W150
from research.atr_sizer.judge import trades
from research.atr_sizer.judge_b150 import with_w
from research.atr_sizer.judge_filter import cap_time
from research.zlema_target import innov as I
from research.zlema_target.build import FOLDS

OUT = HERE / "verdict_bwf.json"
PLACEBOS = [r for r in RUNS_W150 if r.startswith("plw")]


def audit(arms: dict) -> dict:
    cuts = json.loads((HERE / "bw_cuts.json").read_text())
    tr_of = {f["fold_id"]: f["train_timerange"] for f in json.loads((FOLDS / "plan_bwf_b150.json").read_text())["folds"]}
    x = with_w(arms["bwf_b150"], "bwf_b150")
    sig = x.current_time - pd.Timedelta(minutes=15)
    off = np.full(len(x), np.nan)
    for pair, idx in x.groupby("pair").indices.items():
        off[idx] = bb_width(pair).reindex(pd.DatetimeIndex(sig.iloc[idx])).to_numpy()
    want = np.where(off > x.fold_id.map(tr_of).map(cuts).astype(float).to_numpy(), 1.0, 0.0)
    zero_exec = int((x.w == 0).sum()) + sum(int((with_w(arms[p], p).w == 0).sum()) for p in PLACEBOS)
    logged_vs_off = np.abs(x.atr_pct_roll.to_numpy() - off)
    return {"executed_with_zero_weight": zero_exec, "unlogged_bwf": int(x.w.isna().sum()),
            "flag_agreement_executed": round(float((x.w.to_numpy() == want).mean()), 4),
            "max_abs_logged_minus_offline_bb_width": float(np.nanmax(logged_vs_off))}


def main() -> int:
    arms = {r: trades(r) for r in ["ctl_b150", "atrf_b150", *RUNS_W150]}
    au = audit(arms)
    refused = au["executed_with_zero_weight"] > 0 or au["flag_agreement_executed"] < 0.99
    doc, conds = {"audit": au, "eras": {}}, []
    for era in ("early", "late"):
        e = {k: v[v.era == era] for k, v in arms.items()}
        days = sorted(set().union(*[set(v.day) for v in e.values()]))
        daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in e.items()}
        pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
        diff = daily["bwf_b150"] - np.mean([daily[p] for p in PLACEBOS], axis=0)
        ci = I.ci(diff[pick].sum(axis=1))
        h2h = daily["bwf_b150"] - daily["atrf_b150"]
        net = {k: round(float(v.net5.sum()), 2) for k, v in e.items()}
        ct = {k: cap_time(v) for k, v in e.items()}
        pls = np.array([net[p] for p in PLACEBOS])
        per_cap = {k: round(net[k] / ct[k] * 1e4, 4) for k in net}      # net5 per 10,000 stake-hours
        n = {k: int(len(v)) for k, v in e.items()}
        res = {"n": n, "kept_share_vs_ctl": {k: round(n[k] / n["ctl_b150"], 4) for k in n}, "net5": net,
               "net15": {k: round(float(v.net15.sum()), 2) for k, v in e.items()},
               "net5_per_10k_stake_hours": per_cap,
               "placebo_net5_mean": round(float(pls.mean()), 2), "placebo_net5_sd": round(float(pls.std(ddof=1)), 2),
               "placebo_per_cap_mean": round(float(np.mean([per_cap[p] for p in PLACEBOS])), 4),
               "bwf_rank_among_placebos": int((pls >= net["bwf_b150"]).sum()) + 1,
               "bwf_minus_placebo_mean": round(float(diff.sum()), 2), "bwf_minus_placebo_mean_ci": ci,
               "bwf_minus_atrf": round(float(h2h.sum()), 2), "bwf_minus_atrf_ci": I.ci(h2h[pick].sum(axis=1))}
        conds += [net["bwf_b150"] > net["ctl_b150"], ci[0] > 0]
        doc["eras"][era] = res
        print(era, json.dumps({k: res[k] for k in ("n", "net5", "net5_per_10k_stake_hours", "placebo_net5_mean",
                                                    "placebo_net5_sd", "placebo_per_cap_mean", "bwf_rank_among_placebos",
                                                    "bwf_minus_placebo_mean_ci", "bwf_minus_atrf", "bwf_minus_atrf_ci")}))
    doc["verdict"] = "REFUSED_AUDIT" if refused else ("PASS" if all(conds) else "FAIL")
    doc["conditions"] = dict(zip(["early_a", "early_b", "late_a", "late_b"], [bool(c) for c in conds]))
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print("audit", json.dumps(au))
    print("verdict", doc["verdict"], doc["conditions"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
