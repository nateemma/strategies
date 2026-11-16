"""056m (preregistration_bbw.json): the ATR% filter within bb_width halves, offline on tgt_raw16 trades.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.atr_sizer.bbw
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from research.atr_sizer.build import HERE
from research.zlema_oracle import predict as P
from research.zlema_oracle import zo
from research.zlema_target import innov as I
from research.zlema_target.build import FOLDS

OUT = HERE / "verdict_bbw.json"
DRAWS = 10_000
FIDS = [f"f{i:02d}" for i in range(2, 15)]
EARLY = FIDS[:6]


def bb_width(pair: str) -> pd.Series:
    d = pd.read_feather(P.DATA / f"{pair.replace('/', '_')}-15m.feather")
    d["date"] = pd.to_datetime(d["date"], utc=True)
    d = d.sort_values("date").reset_index(drop=True)
    c = d["close"].astype(float)
    ma = c.rolling(20, min_periods=1).mean()
    sd = c.rolling(20, min_periods=1).std()
    return pd.Series((4 * sd / ma).to_numpy(), index=d["date"])


def filtered(n5, keep, groups, rng):
    total, sims = 0.0, np.zeros(DRAWS)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        k, v = int(keep[idx].sum()), n5[idx]
        if k == 0:                       # nothing kept: the group contributes 0 in both
            continue
        total += v[keep[idx]].mean() * len(idx)
        if k < len(idx):
            r = rng.random((DRAWS, len(idx))).argsort(axis=1) < k
            sims += (r * v).sum(axis=1) / k * len(idx)
        else:
            sims += v.sum()
    return float(total), sims


def look(series: dict, df: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    """Values of series[pair] at df[col], and the df index they belong to."""
    vals, idx = [], []
    for p, g in df.groupby("pair", sort=False):
        vals.append(series[p].reindex(pd.DatetimeIndex(g[col])).to_numpy())
        idx.append(g.index.to_numpy())
    return np.concatenate(vals), np.concatenate(idx)


def main() -> int:
    pre = HERE / "preregistration_bbw.json"
    if subprocess.run(["git", "status", "--porcelain", "--", str(pre)], cwd=zo.STRAT, capture_output=True,
                      text=True).stdout.strip():
        raise SystemExit("REFUSED: preregistration_bbw.json is not committed and clean")
    cuts = json.loads((HERE / "cuts.json").read_text())
    plan = json.loads((FOLDS / "plan_tgt_raw16.json").read_text())
    tr_of = {f["fold_id"]: f["train_timerange"] for f in plan["folds"]}
    t = zo._trades(plan)
    t = t[t.fold_id.isin(FIDS)].reset_index(drop=True)
    t["era"] = np.where(t.fold_id.isin(EARLY), "early", "late")
    t["sig"] = pd.to_datetime(t.open_date, utc=True) - pd.Timedelta(minutes=15)
    cand = P.candidates("nnp", "raw_h16")
    cand["pair"] = cand["pair"].str.replace("_", "/")
    cand = cand[cand.fold != "f00"]              # as 056g: training candidates exclude f00
    bw, atr = {}, {}
    for pair in t.pair.unique():
        bw[pair] = bb_width(pair)
        atr[pair] = P.pair_frame(pair.replace("/", "_")).set_index("date")["atr_pct_roll"]
    v, ix = look(bw, t, "sig")
    t.loc[ix, "bb_width"] = v
    v, ix = look(atr, t, "sig")
    t.loc[ix, "atr_pct_roll"] = v
    cand = cand[cand.pair.isin(bw)].reset_index(drop=True)
    v, ix = look(bw, cand, "date")
    cand.loc[ix, "bb_width"] = v
    purge = pd.Timedelta(minutes=15 * I.H)
    bw_cut = {fid: float(cand.loc[cand["date"] < a - purge, "bb_width"].median())
              for fid, (a, _) in P.windows("nnp").items() if fid in FIDS}
    t["atr_hi"] = t.atr_pct_roll > t.fold_id.map(tr_of).map(cuts).astype(float)
    t["bw_hi"] = t.bb_width > t.fold_id.map(bw_cut)
    t["net5"] = t.profit_abs.astype(float) - t.stake_amount.astype(float) * 2 * 5 / 1e4
    doc, conds = {"bw_cuts": {k: round(v, 5) for k, v in bw_cut.items()},
                  "missing": int(t[["bb_width", "atr_pct_roll"]].isna().any(axis=1).sum()), "eras": {}}, []
    for era in ("early", "late"):
        rng = np.random.default_rng(1)
        e = t[t.era == era].reset_index(drop=True)
        n5, a, b = e.net5.to_numpy(), e.atr_hi.to_numpy(bool), e.bw_hi.to_numpy(bool)
        folds = e.fold_id.to_numpy()
        base = float(n5.sum())
        res = {"n": int(len(e)), "unfiltered_net5": round(base, 2),
               "spearman_atr_bw": round(float(spearmanr(e.atr_pct_roll, e.bb_width, nan_policy="omit").statistic), 4),
               "hi_flag_agreement": round(float((a == b).mean()), 4)}
        for half, m in (("bw_lo", ~b), ("bw_hi", b)):
            idx = np.flatnonzero(m)
            net, sims = filtered(n5[idx], a[idx], folds[idx], rng)
            sub = float(n5[idx].sum())
            p = float((sims >= net).mean())
            res[f"A_{half}"] = {"n": int(len(idx)), "kept_share": round(float(a[idx].mean()), 4),
                                "unfiltered_net5": round(sub, 2), "atr_filtered_net5": round(net, 2),
                                "random_p": round(p, 4)}
            conds.append(net > sub and p < 0.05)
        for name, keep in (("atr", a), ("bw", b)):
            net, sims = filtered(n5, keep, folds, rng)
            res[f"B_{name}_filter"] = {"kept_share": round(float(keep.mean()), 4), "net5": round(net, 2),
                                       "random_p": round(float((sims >= net).mean()), 4)}
        # head to head, capital-neutral within fold
        w = {}
        for name, keep in (("atr", a), ("bw", b)):
            ww = np.zeros(len(e))
            for f in np.unique(folds):
                idx = np.flatnonzero(folds == f)
                if keep[idx].any():
                    ww[idx] = keep[idx] * len(idx) / keep[idx].sum()
            w[name] = ww
        days, inv = np.unique(pd.to_datetime(e.close_date, utc=True).dt.floor("D").to_numpy(), return_inverse=True)
        agg = np.zeros(len(days))
        np.add.at(agg, inv, (w["atr"] - w["bw"]) * n5)
        pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
        res["B_atr_minus_bw"] = round(float(agg.sum()), 2)
        res["B_atr_minus_bw_ci"] = I.ci(agg[pick].sum(axis=1))
        res["cells"] = {f"atr_{'hi' if ah else 'lo'}_bw_{'hi' if bh else 'lo'}":
                        {"n": int(((a == ah) & (b == bh)).sum()),
                         "per_trade_net5": round(float(n5[(a == ah) & (b == bh)].mean()), 4)}
                        for ah in (True, False) for bh in (True, False)}
        doc["eras"][era] = res
        print(era, json.dumps(res), flush=True)
    doc["verdict"] = "PASS" if all(conds) else "FAIL"
    doc["conditions"] = dict(zip(["early_bw_lo", "early_bw_hi", "late_bw_lo", "late_bw_hi"], [bool(c) for c in conds]))
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print("verdict", doc["verdict"], doc["conditions"], "missing", doc["missing"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
