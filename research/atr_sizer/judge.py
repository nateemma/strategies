"""056i verdict (preregistration.json): ATR sizer arm vs control and placebo, with the stake audit.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.atr_sizer.judge
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.atr_sizer.build import HERE
from research.zlema_oracle import predict as P
from research.zlema_oracle import zo
from research.zlema_target import innov as I
from research.zlema_target.build import FOLDS

OUT = HERE / "verdict.json"
EARLY = [f"f{i:02d}" for i in range(2, 8)]
FOLD_IDS = [f"f{i:02d}" for i in range(2, 15)]


def trades(rid: str) -> pd.DataFrame:
    t = zo._trades(json.loads((FOLDS / f"plan_{rid}.json").read_text()))
    t = t[t.fold_id.isin(FOLD_IDS)].reset_index(drop=True)
    t["era"] = np.where(t.fold_id.isin(EARLY), "early", "late")
    st = t.stake_amount.astype(float)
    t["net5"] = t.profit_abs.astype(float) - st * 2 * 5 / 1e4
    t["net15"] = t.profit_abs.astype(float) - st * 2 * 15 / 1e4
    t["day"] = pd.to_datetime(t.close_date, utc=True).dt.floor("D")
    return t


def audit(t: pd.DataFrame) -> dict:
    cuts = json.loads((HERE / "cuts.json").read_text())
    tr_of = {f["fold_id"]: f["train_timerange"] for f in json.loads((FOLDS / "plan_atr_w15.json").read_text())["folds"]}
    log = pd.read_json(HERE / "logs" / "atr_w15.jsonl", lines=True)
    log["current_time"] = pd.to_datetime(log.current_time, utc=True)
    log = log.drop_duplicates(["pair", "current_time"], keep="last")
    x = t.assign(current_time=pd.to_datetime(t.open_date, utc=True)).merge(
        log[["pair", "current_time", "w", "atr_pct_roll"]], on=["pair", "current_time"], how="left")
    sig = pd.to_datetime(x.open_date, utc=True) - pd.Timedelta(minutes=15)
    off = np.full(len(x), np.nan)
    for pair, idx in x.groupby("pair").indices.items():
        pf = P.pair_frame(pair.replace("/", "_")).set_index("date")["atr_pct_roll"]
        off[idx] = pf.reindex(pd.DatetimeIndex(sig.iloc[idx])).to_numpy()
    cut = x.fold_id.map(tr_of).map(cuts).astype(float).to_numpy()
    want = np.where(off > cut, 1.5, 0.5)
    single = (x.n_entries.astype(int) == 1).to_numpy()
    st = x.stake_amount.astype(float).to_numpy()
    uncapped = single & (np.abs(st - 900 * x.w.to_numpy()) < 0.01)
    ok = x.w.notna().to_numpy()
    agree = float((x.w.to_numpy()[ok & uncapped] == want[ok & uncapped]).mean())
    ev = sorted([(pd.Timestamp(o), s) for o, s in zip(x.open_date, st)] +
                [(pd.Timestamp(c), -s) for c, s in zip(x.close_date, st)])
    open_, peak = 0.0, 0.0
    for _, s in ev:
        open_ += s
        peak = max(peak, open_)
    return {"logged_share": round(float(ok.mean()), 4), "flag_agreement_uncapped": round(agree, 4),
            "max_abs_value_diff": float(np.nanmax(np.abs(x.atr_pct_roll.to_numpy() - off))),
            "capped_share_single_entry": round(float(1 - uncapped[single].mean()), 4),
            "hi_share": round(float((x.w == 1.5).mean()), 4), "peak_open_stake": round(peak, 2)}


def main() -> int:
    arms = {k: trades(k) for k in ("tgt_raw16", "atr_w15", "atr_placebo_w15")}
    au = audit(arms["atr_w15"])
    doc = {"audit": au, "eras": {}}
    refused = au["flag_agreement_uncapped"] < 0.99
    conds = []
    for era in ("early", "late"):
        e = {k: v[v.era == era] for k, v in arms.items()}
        days = sorted(set().union(*[set(v.day) for v in e.values()]))
        daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in e.items()}
        diff = daily["atr_w15"] - daily["atr_placebo_w15"]
        pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
        ci = I.ci(diff[pick].sum(axis=1))
        res = {k: {"n": int(len(v)), "net5": round(float(v.net5.sum()), 2), "net15": round(float(v.net15.sum()), 2),
                   "mean_stake": round(float(v.stake_amount.astype(float).mean()), 2)} for k, v in e.items()}
        res["atr_minus_placebo_ci"] = ci
        res["per_fold"] = {f: {"atr_minus_control": round(float(e["atr_w15"][e["atr_w15"].fold_id == f].net5.sum()
                                                             - e["tgt_raw16"][e["tgt_raw16"].fold_id == f].net5.sum()), 2),
                               "atr_minus_placebo": round(float(e["atr_w15"][e["atr_w15"].fold_id == f].net5.sum()
                                                             - e["atr_placebo_w15"][e["atr_placebo_w15"].fold_id == f].net5.sum()), 2)}
                           for f in sorted(e["atr_w15"].fold_id.unique())}
        conds += [res["atr_w15"]["net5"] > res["tgt_raw16"]["net5"], ci[0] > 0]
        doc["eras"][era] = res
        print(era, json.dumps({k: res[k] for k in ("tgt_raw16", "atr_w15", "atr_placebo_w15", "atr_minus_placebo_ci")}))
    doc["verdict"] = "REFUSED_AUDIT" if refused else ("PASS" if all(conds) else "FAIL")
    doc["conditions"] = dict(zip(["early_a", "early_b", "late_a", "late_b"], [bool(c) for c in conds]))
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print("audit", json.dumps(au))
    print("verdict", doc["verdict"], doc["conditions"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
