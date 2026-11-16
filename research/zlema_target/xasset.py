"""056d (xasset_prereg.json): do cross-asset / market-wide inputs make the raw 16-bar return learnable?

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.zlema_target.xasset
"""
from __future__ import annotations

import json
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import talib.abstract as ta

from research.zlema_oracle import predict as P
from research.zlema_oracle import zo
from research.zlema_target import innov as I
from research.zlema_target.build import HERE
from utils.TrendOracleSignals import zlema

PREREG = HERE / "xasset_prereg.json"
OUT = HERE / "xasset_verdict.json"
BOOK = ["AAVE", "AVAX", "BCH", "DOT", "LINK", "LTC", "NEAR", "SOL", "XRP", "ZEC"]
UNIVERSE = ["BTC", "ETH"] + BOOK
TARGETS = ("raw_h16", "mpath_h16", "inn24_h16")


def load(sym: str) -> pd.DataFrame:
    d = pd.read_feather(P.DATA / f"{sym}_USDT-15m.feather")
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.sort_values("date").drop_duplicates("date").reset_index(drop=True)


def market() -> pd.DataFrame:
    lc = pd.concat({s: load(s).set_index("date")["close"].astype(float).pipe(np.log) for s in UNIVERSE}, axis=1)
    lc = lc.sort_index()
    m = pd.DataFrame(index=lc.index)
    for k in (1, 4, 16, 48):
        r = lc - lc.shift(k)   # NaN where a pair lacks either bar: excluded from the mean (causal)
        m[f"mkt_ret_{k}"] = r.mean(axis=1)
        if k == 16:
            m["breadth16"] = (r > 0).sum(axis=1) / r.notna().sum(axis=1)
            m["disp16"] = r.std(axis=1)
    b = load("BTC")
    bc = b["close"].astype(float)
    bt = pd.DataFrame({"date": b["date"]})
    for n in (12, 24, 48):
        lz = np.log(zlema(bc, n))
        for k in (1, 4, 16):
            bt[f"btc_zl{n}_s{k}"] = lz - lz.shift(k)
    for k in (1, 4, 16, 48):
        bt[f"btc_ret_{k}"] = np.log(bc) - np.log(bc.shift(k))
    bt["btc_rsi14"] = ta.RSI(b, timeperiod=14)
    bt["btc_atr_pct"] = ta.ATR(b, timeperiod=14) / bc
    e = load("ETH")
    et = pd.DataFrame({"date": e["date"]})
    for k in (4, 16):
        et[f"eth_ret_{k}"] = np.log(e["close"].astype(float)).diff(k)
    out = m.reset_index().rename(columns={"index": "date"})
    return out.merge(bt, on="date", how="left").merge(et, on="date", how="left")


ADDED = (["mkt_ret_1", "mkt_ret_4", "mkt_ret_16", "mkt_ret_48", "breadth16", "disp16"]
         + [f"btc_zl{n}_s{k}" for n in (12, 24, 48) for k in (1, 4, 16)]
         + [f"btc_ret_{k}" for k in (1, 4, 16, 48)] + ["btc_rsi14", "btc_atr_pct", "eth_ret_4", "eth_ret_16"]
         + ["rel_ret_4", "rel_ret_16", "rel_ret_48"])


def walk(d, wins, name, feats, null_seed=None, coefs=None):
    pred = pd.Series(np.nan, index=d.index)
    purge = pd.Timedelta(minutes=15 * I.H)
    X = d.assign(persist=d[f"P_{name}"])[feats]
    y_all = (d[f"T_{name}"] > 0).astype(int).to_numpy()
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
            m = P.model().fit(X[tr], y)
        if coefs is not None:
            coefs.append(pd.Series(m[-1].coef_[0], index=feats))
        pred[te] = (m.predict_proba(X[te])[:, 1] > 0.5).astype(float)
    return pred


def main() -> int:
    ts = subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(PREREG)], cwd=zo.STRAT,
                        capture_output=True, text=True).stdout.strip()
    if not ts or subprocess.run(["git", "status", "--porcelain", "--", str(PREREG)], cwd=zo.STRAT,
                                capture_output=True, text=True).stdout.strip():
        raise SystemExit("REFUSED: xasset_prereg.json is not committed and clean")
    pairs = sorted({p.stem.split("__")[0] for p in P.SINK.glob("NNP_ZL_raw_h16_f*/*.feather")})
    if sorted(p.split("_")[0] for p in pairs) != sorted(BOOK):
        raise SystemExit(f"REFUSED: book pairs {pairs} differ from the registered universe")
    pf = {p: P.pair_frame(p) for p in pairs}
    prices = {p: pd.read_feather(P.DATA / f"{p}-15m.feather").sort_values("date").reset_index(drop=True)["close"]
              .astype(float) for p in pairs}
    d = I.frame(pf, prices)
    d = d.merge(market(), on="date", how="left")
    for k in (4, 16, 48):
        d[f"rel_ret_{k}"] = d[f"ret_{k}"] - d[f"mkt_ret_{k}"]
    base, aug, cross = P.FEATS, P.FEATS + ADDED, ["persist"] + ADDED
    wins = P.windows("nnp")
    doc = {"n": int(len(d)), "added_missing_share": {c: round(float(d[c].isna().mean()), 4) for c in ADDED},
           "targets": {}}
    refused = []
    for name in TARGETS:
        coefs = []
        pb, pa = walk(d, wins, name, base), walk(d, wins, name, aug, coefs=coefs)
        pc = walk(d, wins, name, cross)
        nulls = [walk(d, wins, name, aug, null_seed=s) for s in range(20)] if name == "raw_h16" else []
        res = {}
        for era in ("early", "late"):
            m = ((d["era"] == era) & pb.notna() & pa.notna()).to_numpy()
            dd = d[m]
            inv, nd, pick = I.boot_index(dd, np.random.default_rng(P.SEED))
            t = (dd[f"T_{name}"] > 0).to_numpy()
            r = dd["ret16"].to_numpy()
            b, a, c = (x[m].astype(bool).to_numpy() for x in (pb, pa, pc))
            bb, ba_ = I.ba_boot(t, b, inv, nd, pick), I.ba_boot(t, a, inv, nd, pick)
            sa = I.spread_boot(r, a, inv, nd, pick)
            res[era] = {"n": int(len(dd)), "base_rate": round(float(t.mean()), 4),
                        "base_BA": round(P.ba(t, b), 4), "aug_BA": round(P.ba(t, a), 4),
                        "cross_only_BA": round(P.ba(t, c), 4), "aug_minus_base_ci": I.ci(ba_ - bb),
                        "aug_spread": round(float(r[a].mean() - r[~a].mean()), 5) if a.any() and (~a).any() else None,
                        "aug_spread_ci": I.ci(sa),
                        "base_spread": round(float(r[b].mean() - r[~b].mean()), 5) if b.any() and (~b).any() else None,
                        "aug_up_share": round(float(a.mean()), 4)}
            if nulls:
                nb = [P.ba(t, x[m].astype(bool).to_numpy()) for x in nulls]
                res[era]["null_mean"], res[era]["null_sd"] = round(float(np.mean(nb)), 4), round(float(np.std(nb)), 4)
                if abs(np.mean(nb) - 0.5) > 0.01:
                    refused.append(era)
        cm = pd.concat(coefs, axis=1).mean(axis=1)
        res["top_added_coefs"] = cm[ADDED].abs().sort_values(ascending=False).head(8).round(4).to_dict()
        if name == "raw_h16":
            res["verdict"] = "PASS" if all(res[e]["aug_minus_base_ci"][0] > 0 and res[e]["aug_spread_ci"][0] > 0
                                          for e in ("early", "late")) else "FAIL"
        doc["targets"][name] = res
        print(name, json.dumps(res), flush=True)
    doc["verdict"] = "REFUSED_NULL" if refused else doc["targets"]["raw_h16"]["verdict"]
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print("verdict", doc["verdict"], "missing", {k: v for k, v in doc["added_missing_share"].items() if v > 0.01})
    return 0


if __name__ == "__main__":
    sys.exit(main())
