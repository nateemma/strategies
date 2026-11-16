"""056l: fit R' per fold offline and export its score table for the strategy (preregistration_rtilt.json).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.atr_sizer.r_table

R' = 056e's R without ETH: market features over the config whitelist + BTC. Writes results/r_table.feather
(pair, date = signal bar, train_timerange, prob, hi) and r_table_check.json (R' as the 056f sizer, offline).
"""
from __future__ import annotations

import json
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import talib.abstract as ta

from evaluation.fingerprint import load_config
from research.atr_sizer.build import B150, HERE
from research.zlema_oracle import predict as P
from research.zlema_oracle import zo
from research.zlema_target import innov as I
from research.zlema_target import xasset as X
from research.zlema_target.build import FOLDS
from research.zlema_target.placebo import sized
from utils.TrendOracleSignals import zlema

NAME = "raw_h16"
OUT = HERE / "results" / "r_table.feather"
ADDED = [c for c in X.ADDED if not c.startswith("eth_")]
FEATS = [("btc_atr_rel" if c == "btc_atr_pct" else c) for c in P.FEATS + ADDED]


def whitelist() -> list[str]:
    wl = load_config(str(zo.ROOT / B150))["exchange"]["pair_whitelist"]
    if sorted(p.split("/")[0] for p in wl) != sorted(X.BOOK):
        raise SystemExit(f"REFUSED: whitelist {wl} != the registered book")
    return wl


def market(wl: list[str]) -> pd.DataFrame:
    syms = ["BTC"] + [p.split("/")[0] for p in wl if not p.startswith("BTC/")]
    lc = pd.concat({s: X.load(s).set_index("date")["close"].astype(float).pipe(np.log) for s in syms}, axis=1).sort_index()
    m = pd.DataFrame(index=lc.index)
    for k in (1, 4, 16, 48):
        r = lc - lc.shift(k)
        m[f"mkt_ret_{k}"] = r.mean(axis=1)
        if k == 16:
            m["breadth16"] = (r > 0).sum(axis=1) / r.notna().sum(axis=1)
            m["disp16"] = r.std(axis=1)
    b = X.load("BTC")
    bc = b["close"].astype(float)
    bt = pd.DataFrame({"date": b["date"]})
    for n in (12, 24, 48):
        lz = np.log(zlema(bc, n))
        for k in (1, 4, 16):
            bt[f"btc_zl{n}_s{k}"] = lz - lz.shift(k)
    for k in (1, 4, 16, 48):
        bt[f"btc_ret_{k}"] = np.log(bc) - np.log(bc.shift(k))
    bt["btc_rsi14"] = ta.RSI(b, timeperiod=14)
    atr = ta.ATR(b, timeperiod=14) / bc
    bt["btc_atr_rel"] = atr / atr.rolling(2880, min_periods=960).median()
    return m.reset_index().rename(columns={"index": "date"}).merge(bt, on="date", how="left")


def frames(wl: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = [p.replace("/", "_") for p in wl]
    pf = {p: P.pair_frame(p) for p in pairs}
    prices = {p: pd.read_feather(P.DATA / f"{p}-15m.feather").sort_values("date").reset_index(drop=True)["close"]
              .astype(float) for p in pairs}
    mk = market(wl)
    d = I.frame(pf, prices).merge(mk, on="date", how="left")
    parts = []
    for p in pairs:
        f = pf[p].copy()
        f[f"P_{NAME}"] = I.weighted(prices[p], I.weights(NAME), -I.H).to_numpy()
        parts.append(f.assign(pair=p.replace("_", "/")))
    full = pd.concat(parts, ignore_index=True).merge(mk, on="date", how="left")
    for x in (d, full):
        for k in (4, 16, 48):
            x[f"rel_ret_{k}"] = x[f"ret_{k}"] - x[f"mkt_ret_{k}"]
    return d, full


def main() -> int:
    pre = HERE / "preregistration_rtilt.json"
    if subprocess.run(["git", "status", "--porcelain", "--", str(pre)], cwd=zo.STRAT, capture_output=True,
                      text=True).stdout.strip():
        raise SystemExit("REFUSED: preregistration_rtilt.json is not committed and clean")
    wl = whitelist()
    d, full = frames(wl)
    tr_of = {f["fold_id"]: f["train_timerange"] for f in json.loads((FOLDS / "plan_tgt_raw16.json").read_text())["folds"]}
    purge = pd.Timedelta(minutes=15 * I.H)
    Xd = d.assign(persist=d[f"P_{NAME}"])[FEATS]
    y = (d[f"T_{NAME}"] > 0).astype(int).to_numpy()
    rows = []
    for fid, (a, b) in P.windows("nnp").items():
        tr = (d["date"] < a - purge).to_numpy()
        if len(np.unique(y[tr])) < 2:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = P.model().fit(Xd[tr], y[tr])
        thr = float(np.median(m.predict_proba(Xd[tr])[:, 1]))
        q = full[(full["date"] >= a) & (full["date"] < b)]
        prob = m.predict_proba(q.assign(persist=q[f"P_{NAME}"])[FEATS])[:, 1]
        rows.append(pd.DataFrame({"pair": q["pair"].to_numpy(), "date": q["date"].to_numpy(),
                                  "train_timerange": tr_of[fid], "fold_id": fid, "prob": prob, "hi": prob > thr}))
    tab = pd.concat(rows, ignore_index=True)
    OUT.parent.mkdir(exist_ok=True)
    tab.to_feather(OUT)
    # reported offline check: R' as the 056f capital-neutral sizer on tgt_raw16 trades, f02-f14
    t = zo._trades(json.loads((FOLDS / "plan_tgt_raw16.json").read_text()))
    t = t[~t.fold_id.isin(["f00", "f01"])].reset_index(drop=True)
    t["date"] = pd.to_datetime(t.open_date, utc=True) - pd.Timedelta(minutes=15)
    t = t.merge(tab[["pair", "date", "fold_id", "hi"]], on=["pair", "date", "fold_id"], how="left")
    chk = {"table_rows": int(len(tab)), "folds": sorted(tab.fold_id.unique())}
    for era in ("early", "late"):
        e = t[t.era == era].reset_index(drop=True)
        n5 = (e.profit_abs.astype(float) - e.stake_amount.astype(float) * 2 * 5 / 1e4).to_numpy()
        ok = e["hi"].notna().to_numpy()
        net, sims = sized(n5, e["hi"].fillna(False).to_numpy(bool), e.fold_id.to_numpy(), ok, np.random.default_rng(1))
        chk[era] = {"unscored": int((~ok).sum()), "unsized_net5": round(float(n5.sum()), 2),
                    "Rprime_sized_net5": round(net, 2), "random_p": round(float((sims >= net).mean()), 4)}
    (HERE / "r_table_check.json").write_text(json.dumps(chk, indent=1) + "\n")
    print(json.dumps(chk))
    return 0


if __name__ == "__main__":
    sys.exit(main())
