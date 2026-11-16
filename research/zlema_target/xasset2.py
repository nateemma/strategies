"""056e (xasset2_prereg.json): relative BTC vol (R) and boosted trees (T) on the 056d cross-asset screen.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.zlema_target.xasset2
"""
from __future__ import annotations

import json
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from research.zlema_oracle import predict as P
from research.zlema_oracle import zo
from research.zlema_target import innov as I
from research.zlema_target import xasset as X
from research.zlema_target.build import HERE

PREREG = HERE / "xasset2_prereg.json"
OUT = HERE / "xasset2_verdict.json"
NAME = "raw_h16"


def hgb():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                                          early_stopping=False, random_state=1)


def walk(d, wins, feats, make, null_seed=None):
    pred = pd.Series(np.nan, index=d.index)
    purge = pd.Timedelta(minutes=15 * I.H)
    Xf = d.assign(persist=d[f"P_{NAME}"])[feats]
    y_all = (d[f"T_{NAME}"] > 0).astype(int).to_numpy()
    for i, (fid, (a, _)) in enumerate(wins.items()):
        te = (d["fold"] == fid).to_numpy()
        tr = (d["date"] < a - purge).to_numpy()
        if not te.any() or len(np.unique(y_all[tr])) < 2:
            continue
        y = y_all[tr]
        if null_seed is not None:
            y = P.day_permute(y, d.loc[tr, "date"], np.random.default_rng(1000 * null_seed + i))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = make().fit(Xf[tr], y)
        pred[te] = (m.predict_proba(Xf[te])[:, 1] > 0.5).astype(float)
    return pred


def main() -> int:
    if not subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(PREREG)], cwd=zo.STRAT, capture_output=True,
                          text=True).stdout.strip() or subprocess.run(
            ["git", "status", "--porcelain", "--", str(PREREG)], cwd=zo.STRAT, capture_output=True,
            text=True).stdout.strip():
        raise SystemExit("REFUSED: xasset2_prereg.json is not committed and clean")
    pairs = sorted({p.stem.split("__")[0] for p in P.SINK.glob("NNP_ZL_raw_h16_f*/*.feather")})
    if sorted(p.split("_")[0] for p in pairs) != sorted(X.BOOK):
        raise SystemExit(f"REFUSED: book pairs {pairs} differ from the registered universe")
    pf = {p: P.pair_frame(p) for p in pairs}
    prices = {p: pd.read_feather(P.DATA / f"{p}-15m.feather").sort_values("date").reset_index(drop=True)["close"]
              .astype(float) for p in pairs}
    mk = X.market()
    mk["btc_atr_rel"] = mk["btc_atr_pct"] / mk["btc_atr_pct"].rolling(2880, min_periods=960).median()
    d = I.frame(pf, prices).merge(mk, on="date", how="left")
    for k in (4, 16, 48):
        d[f"rel_ret_{k}"] = d[f"ret_{k}"] - d[f"mkt_ret_{k}"]
    base = P.FEATS
    aug = P.FEATS + X.ADDED
    aug_rel = [("btc_atr_rel" if c == "btc_atr_pct" else c) for c in aug]
    wins = P.windows("nnp")
    arms = {"base": (base, P.model), "R": (aug_rel, P.model), "T": (aug, hgb),
            "T_rel": (aug_rel, hgb), "T_base": (base, hgb)}
    preds = {k: walk(d, wins, f, m) for k, (f, m) in arms.items()}
    print("fitted", flush=True)
    nulls = {k: [walk(d, wins, *arms[k], null_seed=s) for s in range(20)] for k in ("R", "T")}
    doc = {"n": int(len(d)), "btc_atr_rel_missing": round(float(d["btc_atr_rel"].isna().mean()), 4), "arms": {}}
    for k in arms:
        if k == "base":
            continue
        res = {}
        for era in ("early", "late"):
            m = ((d["era"] == era) & preds["base"].notna() & preds[k].notna()).to_numpy()
            dd = d[m]
            inv, nd, pick = I.boot_index(dd, np.random.default_rng(P.SEED))
            t = (dd[f"T_{NAME}"] > 0).to_numpy()
            r = dd["ret16"].to_numpy()
            b, a = (preds[x][m].astype(bool).to_numpy() for x in ("base", k))
            res[era] = {"n": int(len(dd)), "base_BA": round(P.ba(t, b), 4), "arm_BA": round(P.ba(t, a), 4),
                        "arm_minus_base_ci": I.ci(I.ba_boot(t, a, inv, nd, pick) - I.ba_boot(t, b, inv, nd, pick)),
                        "arm_spread": round(float(r[a].mean() - r[~a].mean()), 5) if a.any() and (~a).any() else None,
                        "arm_spread_ci": I.ci(I.spread_boot(r, a, inv, nd, pick)),
                        "arm_up_share": round(float(a.mean()), 4)}
            if k in nulls:
                nb = [P.ba(t, x[m].astype(bool).to_numpy()) for x in nulls[k]]
                res[era]["null_mean"], res[era]["null_sd"] = round(float(np.mean(nb)), 4), round(float(np.std(nb)), 4)
                res[era]["null_ok"] = bool(abs(np.mean(nb) - 0.5) <= 0.01)
        if k in nulls:
            if not all(res[e]["null_ok"] for e in ("early", "late")):
                res["verdict"] = "REFUSED_NULL"
            else:
                res["verdict"] = "PASS" if all(res[e]["arm_minus_base_ci"][0] > 0 and res[e]["arm_spread_ci"][0] > 0
                                              for e in ("early", "late")) else "FAIL"
        doc["arms"][k] = res
        print(k, json.dumps(res), flush=True)
    doc["verdict"] = {k: doc["arms"][k]["verdict"] for k in ("R", "T")}
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print("verdict", doc["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
