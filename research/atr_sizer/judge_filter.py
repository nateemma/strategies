"""056k verdict (preregistration_filter.json): ATR% entry filter at stake 150 vs control and ten random filters.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.atr_sizer.judge_filter
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.atr_sizer.build import HERE, RUNS_F150
from research.atr_sizer.judge import trades
from research.atr_sizer.judge_b150 import with_w
from research.zlema_oracle import predict as P
from research.zlema_target import innov as I
from research.zlema_target.build import FOLDS

OUT = HERE / "verdict_filter.json"
PLACEBOS = [r for r in RUNS_F150 if r.startswith("plf")]


def cap_time(t: pd.DataFrame) -> float:
    h = (pd.to_datetime(t.close_date, utc=True) - pd.to_datetime(t.open_date, utc=True)).dt.total_seconds() / 3600
    return float((t.stake_amount.astype(float) * h).sum())


def audit(arms: dict) -> dict:
    cuts = json.loads((HERE / "cuts.json").read_text())
    tr_of = {f["fold_id"]: f["train_timerange"] for f in json.loads((FOLDS / "plan_atrf_b150.json").read_text())["folds"]}
    x = with_w(arms["atrf_b150"], "atrf_b150")
    sig = x.current_time - pd.Timedelta(minutes=15)
    off = np.full(len(x), np.nan)
    for pair, idx in x.groupby("pair").indices.items():
        pf = P.pair_frame(pair.replace("/", "_")).set_index("date")["atr_pct_roll"]
        off[idx] = pf.reindex(pd.DatetimeIndex(sig.iloc[idx])).to_numpy()
    want = np.where(off > x.fold_id.map(tr_of).map(cuts).astype(float).to_numpy(), 1.0, 0.0)
    zero_exec = int((x.w == 0).sum()) + sum(int((with_w(arms[p], p).w == 0).sum()) for p in PLACEBOS)
    return {"executed_with_zero_weight": zero_exec, "unlogged_atrf": int(x.w.isna().sum()),
            "flag_agreement_executed": round(float((x.w.to_numpy() == want).mean()), 4)}


def main() -> int:
    arms = {r: trades(r) for r in ["ctl_b150", "atr_b150", *RUNS_F150]}
    au = audit(arms)
    refused = au["executed_with_zero_weight"] > 0 or au["flag_agreement_executed"] < 0.99
    doc, conds = {"audit": au, "eras": {}}, []
    for era in ("early", "late"):
        e = {k: v[v.era == era] for k, v in arms.items()}
        days = sorted(set().union(*[set(v.day) for v in e.values()]))
        daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in e.items()}
        diff = daily["atrf_b150"] - np.mean([daily[p] for p in PLACEBOS], axis=0)
        pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
        ci = I.ci(diff[pick].sum(axis=1))
        net = {k: round(float(v.net5.sum()), 2) for k, v in e.items()}
        ct = {k: cap_time(v) for k, v in e.items()}
        pls = np.array([net[p] for p in PLACEBOS])
        per_cap = {k: round(net[k] / ct[k] * 1e4, 4) for k in net}      # net5 per 10,000 stake-hours
        res = {"n": {k: int(len(v)) for k, v in e.items()}, "net5": net,
               "net15": {k: round(float(v.net15.sum()), 2) for k, v in e.items()},
               "net5_per_10k_stake_hours": per_cap,
               "placebo_net5_mean": round(float(pls.mean()), 2), "placebo_net5_sd": round(float(pls.std(ddof=1)), 2),
               "placebo_per_cap_mean": round(float(np.mean([per_cap[p] for p in PLACEBOS])), 4),
               "atrf_rank_among_placebos": int((pls >= net["atrf_b150"]).sum()) + 1,
               "atrf_minus_placebo_mean": round(float(diff.sum()), 2), "atrf_minus_placebo_mean_ci": ci}
        conds += [net["atrf_b150"] > net["ctl_b150"], ci[0] > 0]
        doc["eras"][era] = res
        print(era, json.dumps({k: res[k] for k in ("n", "net5", "net5_per_10k_stake_hours", "placebo_net5_mean",
                                                    "placebo_net5_sd", "placebo_per_cap_mean",
                                                    "atrf_rank_among_placebos", "atrf_minus_placebo_mean_ci")}))
    doc["verdict"] = "REFUSED_AUDIT" if refused else ("PASS" if all(conds) else "FAIL")
    doc["conditions"] = dict(zip(["early_a", "early_b", "late_a", "late_b"], [bool(c) for c in conds]))
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print("audit", json.dumps(au))
    print("verdict", doc["verdict"], doc["conditions"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
