"""Where did the width book lose in 2022? DESCRIPTIVE diagnosis (051 follow-up, option 1; no rule is chosen here).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear_anatomy.anatomy

On 045's width-book trades (044 `off` arm: pair, open/close, exit_reason, profit), with binance.us 15m OHLC:
  A  exit-reason mix per era and in B25: count, net5 sum, mean;
  B  2022 months x exit reason;
  C  path: MAE / MFE (low / high vs entry while held, %), hold bars; "gave back" = MFE >= 1% but net < 0;
  D  after the exit: close 16 / 96 bars after a losing exit vs the exit price (did the book sell the low?);
  E  entry context: own and BTC log return over the 16 / 96 bars before entry; dip depth vs the book's typical;
  F  clustering: losses on days when >= 3 pairs exit at a loss (market-wide cascades) vs isolated losses.
Every number is per trade on net5 (USDT, 5 bp slippage). Eras: E0 = 2022, early, late (045); B25 inside late.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.leak_oracle import common as LC
from research.nonprice_gate import common as NC
from research.width_oracle import cells as CL

DATA = LC.STRAT.parents[0] / "data" / "binanceus"
OUT = LC.STRAT / "research" / "bear_anatomy"
BAR = pd.Timedelta(minutes=15)


def _ohlc(pair: str) -> pd.DataFrame:
    d = pd.read_feather(DATA / f"{pair.replace('/', '_')}-15m.feather", columns=["date", "high", "low", "close"])
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.drop_duplicates("date").set_index("date").sort_index()


def load() -> pd.DataFrame:
    t, _ = CL.trades("off")
    t["open_date"] = pd.to_datetime(t["open_date"], utc=True)
    t["net5"] = t["profit_abs"].astype(float) - t["stake_amount"].astype(float) * 2 * 5 / 1e4
    t["era2"] = np.where((t["open_date"] >= NC.B25[0]) & (t["open_date"] < NC.B25[1]), "B25", t["era"])
    t["exit"] = t["exit_reason"].replace({"unclog_1d": "unclog", "unclog_12h": "unclog", "roi": "take_profit",
                                          "force_exit": "other", "metric_overbought": "other"})
    btc = _ohlc("BTC/USDT")["close"]
    cols = {k: [] for k in ("mae", "mfe", "hold", "after16", "after96", "pre16", "pre96", "btc16", "btc96")}
    for pair, g in t.groupby("pair"):
        o = _ohlc(pair)
        lc = np.log(o["close"])
        for _, r in g.iterrows():
            a, b = r["open_date"], r["close_date"] - BAR          # bars held: open .. last bar before close stamp
            w = o.loc[a:b]
            px = float(o["close"].asof(a - BAR))                  # entry ~ signal-bar close
            cols["mae"].append(100 * (w["low"].min() / px - 1) if len(w) else np.nan)
            cols["mfe"].append(100 * (w["high"].max() / px - 1) if len(w) else np.nan)
            cols["hold"].append(len(w))
            ex = lc.asof(r["close_date"] - BAR)
            i = o.index.searchsorted(r["close_date"] - BAR)
            for k, n in (("after16", 16), ("after96", 96)):
                cols[k].append(100 * (np.exp(lc.iloc[i + n] - ex) - 1) if i + n < len(lc) else np.nan)
            s = a - BAR
            j = o.index.searchsorted(s)
            for k, n in (("pre16", 16), ("pre96", 96)):
                cols[k].append(100 * (np.exp(lc.iloc[j] - lc.iloc[j - n]) - 1) if j - n >= 0 and j < len(lc) else np.nan)
            for k, n in (("btc16", 16), ("btc96", 96)):
                cols[k].append(100 * (btc.asof(s) / btc.asof(s - n * BAR) - 1))
        idx = g.index
        for k in cols:
            t.loc[idx, k] = cols[k][-len(idx):]
    day = t["close_date"].dt.floor("D")
    lossday = t[t["net5"] < 0].groupby(day[t["net5"] < 0])["pair"].nunique()
    t["cascade_day"] = day.map(lossday).fillna(0) >= 3
    return t


def table_a(t):
    g = t.groupby(["era2", "exit"])["net5"].agg(n="size", sum="sum", mean="mean").round(2)
    g["share"] = (g["n"] / g.groupby(level=0)["n"].transform("sum")).round(3)
    return g


def main() -> int:
    if NC.busy():
        print("REFUSED: a freqtrade job is running")
        return 2
    t = load()
    t.drop(columns=["entry_fills"], errors="ignore").reset_index(drop=True).to_feather(OUT / "trades_anatomy.feather")
    pd.set_option("display.width", 200)
    L = []
    L.append(("A exit mix by era (B25 split from late)", table_a(t)))
    e0 = t[t["era"] == "E0"]
    L.append(("B 2022 months x exit (net5 sum)",
              e0.pivot_table(index=e0["open_date"].dt.strftime("%Y-%m"), columns="exit", values="net5",
                             aggfunc="sum", fill_value=0).round(0)))
    t["loser"] = t["net5"] < 0
    t["gave_back"] = (t["mfe"] >= 1.0) & t["loser"]
    L.append(("C path by era x winner/loser (median MAE/MFE %, hold bars; gave-back share of losers)",
              t.groupby(["era2", "loser"]).agg(n=("net5", "size"), mae=("mae", "median"), mfe=("mfe", "median"),
                                               hold=("hold", "median"), net=("net5", "sum")).round(2)))
    L.append(("C2 gave back (MFE >= 1% then lost)",
              t[t["loser"]].groupby("era2").agg(losers=("net5", "size"), gave_back=("gave_back", "mean"),
                                                gb_net=("net5", lambda s: s[t.loc[s.index, "gave_back"]].sum())).round(3)))
    lo = t[t["loser"] & t["exit"].isin(["trailing_stop_loss", "stop_loss", "unclog"])]
    L.append(("D after a losing stop / unclog exit: % move of close 16 / 96 bars later (median; share up)",
              lo.groupby(["era2", "exit"]).agg(n=("net5", "size"), a16=("after16", "median"), a96=("after96", "median"),
                                               up96=("after96", lambda s: (s > 0).mean())).round(3)))
    L.append(("E entry context (median %): own / BTC return over 16 and 96 bars before entry",
              t.groupby(["era2", "loser"]).agg(pre16=("pre16", "median"), pre96=("pre96", "median"),
                                               btc16=("btc16", "median"), btc96=("btc96", "median")).round(2)))
    L.append(("F cascade days (>= 3 pairs lose on the same exit day)",
              t.groupby(["era2", "cascade_day"])["net5"].agg(n="size", sum="sum", mean="mean").round(2)))
    txt = "\n\n".join(f"## {h}\n\n```\n{df.to_string()}\n```" for h, df in L)
    (OUT / "anatomy.md").write_text("# 2022 loss anatomy (descriptive)\n\n" + txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
