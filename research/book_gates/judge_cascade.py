"""056t verdict (preregistration_cascade_up.json): post-cascade x2 up-size on the bb_width + volreg book vs the book
without it (bwv_b150) and ten random x2 up-sizes of the same share, per era; f15 reported.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.book_gates.judge_cascade
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.atr_sizer import judge_f15 as F
from research.atr_sizer.judge import trades
from research.atr_sizer.judge_b150 import logged
from research.atr_sizer.judge_filter import cap_time
from research.book_gates.arms_cascade import RUNS
from research.book_gates.screen_cascade import prior_losers
from research.book_gates.screen_volreg import HERE
from research.zlema_target import innov as I

OUT = HERE / "verdict_cascade_up.json"
PLACEBOS = [r for r in RUNS if r.startswith("plc")]
KEY = ["pair", "open_date", "close_date", "profit_abs"]


def with_log(t: pd.DataFrame, rid: str) -> pd.DataFrame:
    g = logged(rid)[["pair", "current_time", "w", "cw", "cascade"]]
    return t.assign(current_time=pd.to_datetime(t.open_date, utc=True)).merge(g, on=["pair", "current_time"], how="left")


def audit(arms: dict) -> dict:
    x = with_log(arms["cup_b150"], "cup_b150")
    k_off = np.zeros(len(x), dtype=int)
    for _, idx in x.groupby("fold_id").indices.items():
        k_off[idx] = prior_losers(x.iloc[idx].reset_index(drop=True))
    agree = float(((x.cascade.to_numpy() >= 3) == (k_off >= 3)).mean())
    zero, up, capped = 0, 0, 0
    for r in ["cup_b150", *PLACEBOS]:
        y = with_log(arms[r], r)
        zero += int((y.w == 0).sum())
        hit = (y.cw == 2.0).to_numpy()
        up += int(hit.sum())
        capped += int((hit & (y.stake_amount.astype(float).to_numpy() < 299.99)).sum())
    a = arms["nuc_b150"][KEY].reset_index(drop=True)
    b = arms["bwv_b150"][arms["bwv_b150"].fold_id == "f08"][KEY].reset_index(drop=True)
    null_ok = len(a) == len(b) and bool((a.astype(str).to_numpy() == b.astype(str).to_numpy()).all())
    return {"null_identical_f08": null_ok, "null_n": len(a), "bwv_f08_n": len(b), "executed_with_zero_weight": zero,
            "unlogged_cup": int(x.w.isna().sum()), "hit_flag_agreement_vs_offline_recount": round(agree, 4),
            "cup_hit_share": round(float((x.cw == 2.0).mean()), 4), "x2_entries": up, "x2_capped": capped,
            "x2_capped_share": round(capped / max(up, 1), 4)}


def main() -> int:
    arms = {r: trades(r) for r in ["bwv_b150", *RUNS]}
    au = audit(arms)
    refused = (not au["null_identical_f08"]) or au["executed_with_zero_weight"] > 0 or \
        au["hit_flag_agreement_vs_offline_recount"] < 0.99 or au["x2_capped_share"] > 0.05
    arms.pop("nuc_b150")
    doc, conds = {"audit": au, "eras": {}}, []
    for era in ("early", "late"):
        e = {k: v[v.era == era] for k, v in arms.items()}
        days = sorted(set().union(*[set(v.day) for v in e.values()]))
        daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in e.items()}
        pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
        diff = daily["cup_b150"] - np.mean([daily[p] for p in PLACEBOS], axis=0)
        ci = I.ci(diff[pick].sum(axis=1))
        h2h = daily["cup_b150"] - daily["bwv_b150"]
        net = {k: round(float(v.net5.sum()), 2) for k, v in e.items()}
        pc = {k: round(net[k] / cap_time(v) * 1e4, 4) for k, v in e.items()}
        pls = np.array([net[p] for p in PLACEBOS])
        res = {"n": {k: int(len(e[k])) for k in ("bwv_b150", "cup_b150")},
               "net5": {k: net[k] for k in ("bwv_b150", "cup_b150")},
               "net15": {k: round(float(e[k].net15.sum()), 2) for k in ("bwv_b150", "cup_b150")},
               "net5_per_10k_stake_hours": {"bwv_b150": pc["bwv_b150"], "cup_b150": pc["cup_b150"],
                                            "placebo_mean": round(float(np.mean([pc[p] for p in PLACEBOS])), 4)},
               "placebo_net5": [net[p] for p in PLACEBOS], "placebo_net5_mean": round(float(pls.mean()), 2),
               "rank_among_placebos": int((pls >= net["cup_b150"]).sum()) + 1,
               "cup_minus_placebo_mean": round(float(diff.sum()), 2), "cup_minus_placebo_mean_ci": ci,
               "cup_minus_bwv": round(float(h2h.sum()), 2), "cup_minus_bwv_ci": I.ci(h2h[pick].sum(axis=1))}
        conds += [net["cup_b150"] > net["bwv_b150"], ci[0] > 0]
        doc["eras"][era] = res
        print(era, json.dumps({k: v for k, v in res.items() if k != "placebo_net5"}))
    f = {r: F.trades(r) for r in ("bwv15", "cup15")}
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
