"""056n verdict (preregistration_brk.json): tgt_raw16 on breakout_gbb. Q2 (vs the gbb book) judged here; Q1 needs brkt_b150.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.atr_sizer.judge_brk
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.atr_sizer.bbw import bb_width
from research.atr_sizer.build import HERE
from research.atr_sizer.judge import trades
from research.atr_sizer.judge_filter import cap_time
from research.zlema_oracle import predict as P
from research.zlema_target import innov as I
from research.zlema_target.build import FOLDS

OUT = HERE / "verdict_brk.json"


def diff_ci(a: pd.DataFrame, b: pd.DataFrame):
    days = sorted(set(a.day) | set(b.day))
    d = (a.groupby("day").net5.sum().reindex(days, fill_value=0.0) - b.groupby("day").net5.sum().reindex(days, fill_value=0.0)).to_numpy()
    pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
    return round(float(d.sum()), 2), I.ci(d[pick].sum(axis=1))


def main() -> int:
    arms = {r: trades(r) for r in ("brk_b150", "ctl_b150")}
    have_brkt = all(f.get("status") == "evaluated" for f in json.loads(
        (FOLDS / "results_brkt_b150_seed1.json").read_text())["folds"])
    if have_brkt:
        arms["brkt_b150"] = trades("brkt_b150")
    b = arms["brk_b150"]
    tags_ok = bool(b.enter_tag.astype(str).str.contains("momentum").all())
    cuts = json.loads((HERE / "cuts.json").read_text())
    bw_cuts = json.loads((HERE / "verdict_bbw.json").read_text())["bw_cuts"]
    tr_of = {f["fold_id"]: f["train_timerange"] for f in json.loads((FOLDS / "plan_brk_b150.json").read_text())["folds"]}
    sig = pd.to_datetime(b.open_date, utc=True) - pd.Timedelta(minutes=15)
    atr_v, bw_v = np.full(len(b), np.nan), np.full(len(b), np.nan)
    for pair, idx in b.groupby("pair").indices.items():
        atr_v[idx] = P.pair_frame(pair.replace("/", "_")).set_index("date")["atr_pct_roll"].reindex(
            pd.DatetimeIndex(sig.iloc[idx])).to_numpy()
        bw_v[idx] = bb_width(pair).reindex(pd.DatetimeIndex(sig.iloc[idx])).to_numpy()
    b = b.assign(atr_hi=atr_v > b.fold_id.map(tr_of).map(cuts).astype(float), bw_hi=bw_v > b.fold_id.map(bw_cuts))
    doc = {"instrument": {"momentum_tags": tags_ok, "brkt_available": have_brkt,
                          "exit_reasons": b.exit_reason.value_counts().to_dict()}, "eras": {}}
    q1, q2 = [], []
    for era in ("early", "late"):
        e = {k: v[v.era == era] for k, v in arms.items()}
        be = b[b.era == era]
        res = {k: {"n": int(len(v)), "net5": round(float(v.net5.sum()), 2), "net15": round(float(v.net15.sum()), 2),
                   "per_10k_stake_hours": round(float(v.net5.sum()) / cap_time(v) * 1e4, 4) if len(v) else None,
                   "per_trade_net5": round(float(v.net5.mean()), 4) if len(v) else None} for k, v in e.items()}
        res["Q2_brk_minus_ctl"], res["Q2_ci"] = diff_ci(e["brk_b150"], e["ctl_b150"])
        q2.append(res["Q2_ci"][0] > 0)
        if have_brkt:
            res["Q1_brk_minus_brkt"], res["Q1_ci"] = diff_ci(e["brk_b150"], e["brkt_b150"])
            q1.append(res["Q1_ci"][0] > 0)
        res["per_fold_n"] = be.fold_id.value_counts().sort_index().to_dict()
        res["cells"] = {f"atr_{'hi' if ah else 'lo'}_bw_{'hi' if bh else 'lo'}":
                        {"n": int(((be.atr_hi == ah) & (be.bw_hi == bh)).sum()),
                         "per_trade_net5": round(float(be.net5[(be.atr_hi == ah) & (be.bw_hi == bh)].mean()), 4)
                         if ((be.atr_hi == ah) & (be.bw_hi == bh)).any() else None}
                        for ah in (True, False) for bh in (True, False)}
        doc["eras"][era] = res
        print(era, json.dumps(res))
    doc["verdict"] = {"Q2": ("REFUSED" if not tags_ok else "PASS" if all(q2) else "FAIL"),
                      "Q1": ("PENDING_brkt" if not have_brkt else "REFUSED" if not tags_ok else "PASS" if all(q1) else "FAIL")}
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print("instrument", json.dumps(doc["instrument"]))
    print("verdict", doc["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
