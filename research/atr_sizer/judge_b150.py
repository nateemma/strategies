"""056j verdict (preregistration_b150.json): ATR sizer at stake 150 vs control and the mean of ten placebos.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.atr_sizer.judge_b150
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.atr_sizer.build import HERE, RUNS_B150
from research.atr_sizer.judge import trades
from research.zlema_oracle import predict as P
from research.zlema_target import innov as I
from research.zlema_target.build import FOLDS

OUT = HERE / "verdict_b150.json"
BASE = 150.0
PLACEBOS = [r for r in RUNS_B150 if r.startswith("pl")]


def logged(rid: str) -> pd.DataFrame:
    g = pd.read_json(HERE / "logs" / f"{rid}.jsonl", lines=True)
    g["current_time"] = pd.to_datetime(g.current_time, utc=True)
    return g.drop_duplicates(["pair", "current_time"], keep="last")


def with_w(t: pd.DataFrame, rid: str) -> pd.DataFrame:
    return t.assign(current_time=pd.to_datetime(t.open_date, utc=True)).merge(
        logged(rid)[["pair", "current_time", "w", "atr_pct_roll"]], on=["pair", "current_time"], how="left")


def audit(arms: dict) -> dict:
    cuts = json.loads((HERE / "cuts.json").read_text())
    tr_of = {f["fold_id"]: f["train_timerange"] for f in json.loads((FOLDS / "plan_atr_b150.json").read_text())["folds"]}
    x = with_w(arms["atr_b150"], "atr_b150")
    sig = x.current_time - pd.Timedelta(minutes=15)
    off = np.full(len(x), np.nan)
    for pair, idx in x.groupby("pair").indices.items():
        pf = P.pair_frame(pair.replace("/", "_")).set_index("date")["atr_pct_roll"]
        off[idx] = pf.reindex(pd.DatetimeIndex(sig.iloc[idx])).to_numpy()
    want = np.where(off > x.fold_id.map(tr_of).map(cuts).astype(float).to_numpy(), 1.5, 0.5)
    st = x.stake_amount.astype(float).to_numpy()
    single = (x.n_entries.astype(int) == 1).to_numpy()
    capped = single & (st < BASE * x.w.to_numpy() - 0.01)
    c = with_w(arms["ctl_b150"], "ctl_b150")
    k = ["fold_id", "pair", "open_date"]
    m = x.merge(arms["ctl_b150"][k + ["stake_amount"]].rename(columns={"stake_amount": "st_c"}), on=k)
    m["ratio"] = m.stake_amount.astype(float) / m.st_c.astype(float)
    ev = sorted([(pd.Timestamp(o), s) for o, s in zip(x.open_date, st)] +
                [(pd.Timestamp(cl), -s) for cl, s in zip(x.close_date, st)])
    run, peak = 0.0, 0.0
    for _, s in ev:
        run += s
        peak = max(peak, run)
    return {"ctl_nonunit_weights": int((c.w.fillna(1.0) != 1.0).sum()),
            "flag_agreement": round(float((x.w.to_numpy() == want).mean()), 4),
            "capped_share_single_entry": round(float(capped[single].mean()), 4),
            "matched_trades": int(len(m)),
            "stake_ratio_hi": round(float(m.loc[m.w == 1.5, "ratio"].mean()), 4),
            "stake_ratio_lo": round(float(m.loc[m.w == 0.5, "ratio"].mean()), 4),
            "hi_share": round(float((x.w == 1.5).mean()), 4), "peak_open_stake": round(peak, 2)}


def main() -> int:
    arms = {r: trades(r) for r in RUNS_B150}
    au = audit(arms)
    refused = au["ctl_nonunit_weights"] > 0 or au["flag_agreement"] < 0.99
    doc, conds = {"audit": au, "eras": {}}, []
    for era in ("early", "late"):
        e = {k: v[v.era == era] for k, v in arms.items()}
        days = sorted(set().union(*[set(v.day) for v in e.values()]))
        daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in e.items()}
        pl_mean = np.mean([daily[p] for p in PLACEBOS], axis=0)
        diff = daily["atr_b150"] - pl_mean
        pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
        ci = I.ci(diff[pick].sum(axis=1))
        net = {k: round(float(v.net5.sum()), 2) for k, v in e.items()}
        pls = np.array([net[p] for p in PLACEBOS])
        res = {"n": {k: int(len(v)) for k, v in e.items()}, "net5": net,
               "net15": {k: round(float(v.net15.sum()), 2) for k, v in e.items()},
               "mean_stake": {k: round(float(v.stake_amount.astype(float).mean()), 2) for k in ("ctl_b150", "atr_b150")
                              for v in [e[k]]},
               "placebo_net5_mean": round(float(pls.mean()), 2), "placebo_net5_sd": round(float(pls.std(ddof=1)), 2),
               "atr_rank_among_placebos": int((pls >= net["atr_b150"]).sum()) + 1,
               "atr_minus_placebo_mean": round(float(diff.sum()), 2), "atr_minus_placebo_mean_ci": ci,
               "per_fold_atr_minus_ctl": {f: round(float(e["atr_b150"][e["atr_b150"].fold_id == f].net5.sum()
                                                         - e["ctl_b150"][e["ctl_b150"].fold_id == f].net5.sum()), 2)
                                          for f in sorted(e["atr_b150"].fold_id.unique())}}
        conds += [net["atr_b150"] > net["ctl_b150"], ci[0] > 0]
        doc["eras"][era] = res
        print(era, json.dumps({k: res[k] for k in ("net5", "placebo_net5_mean", "placebo_net5_sd",
                                                    "atr_rank_among_placebos", "atr_minus_placebo_mean_ci")}))
    doc["verdict"] = "REFUSED_AUDIT" if refused else ("PASS" if all(conds) else "FAIL")
    doc["conditions"] = dict(zip(["early_a", "early_b", "late_a", "late_b"], [bool(c) for c in conds]))
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print("audit", json.dumps(au))
    print("verdict", doc["verdict"], doc["conditions"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
