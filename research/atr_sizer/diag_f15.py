"""056p diagnostic (descriptive, nothing judged): why the unfiltered tgt_raw16 book loses on the blind fold f15.

Compares ctl15 (f15) with the same stake-150 control in-sample (ctl_b150, early f02-f07 / late f08-f14) by exit
reason, hold time, pair, cascade days (>= 3 pairs exit at a loss the same day, 052 anatomy rule), signal-bar
bb_width / atr_pct_roll, win rate and win/loss size, and the market (equal-weight book and BTC) over each window.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.atr_sizer.diag_f15
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.atr_sizer import judge as J
from research.atr_sizer import judge_f15 as F
from research.atr_sizer.bbw import bb_width
from research.zlema_oracle import predict as P

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def load() -> pd.DataFrame:
    a = J.trades("ctl_b150")
    b = F.trades("ctl15").assign(era="f15")
    t = pd.concat([a, b], ignore_index=True)
    t["open_date"] = pd.to_datetime(t.open_date, utc=True)
    t["close_date"] = pd.to_datetime(t.close_date, utc=True)
    t["hours"] = (t.close_date - t.open_date).dt.total_seconds() / 3600
    t["sig"] = t.open_date - pd.Timedelta(minutes=15)
    t["win"] = t.net5 > 0
    for pair, idx in t.groupby("pair").indices.items():
        g = t.iloc[idx]
        t.loc[g.index, "bb_width"] = bb_width(pair).reindex(pd.DatetimeIndex(g.sig)).to_numpy()
        pf = P.pair_frame(pair.replace("/", "_")).set_index("date")["atr_pct_roll"]
        t.loc[g.index, "atr_pct_roll"] = pf.reindex(pd.DatetimeIndex(g.sig)).to_numpy()
    lossday = t[t.net5 < 0].groupby(["era", "day"]).pair.nunique()
    t["cascade_day"] = [lossday.get((e, d), 0) >= 3 for e, d in zip(t.era, t.day)]
    return t


def summary(g: pd.DataFrame) -> pd.Series:
    days = g.day.nunique()
    return pd.Series({"n": len(g), "per_day": len(g) / max(days, 1), "net5": g.net5.sum(), "per_trade": g.net5.mean(),
                      "win_rate": g.win.mean(), "avg_win_pct": 100 * g.profit_ratio[g.win].mean(),
                      "avg_loss_pct": 100 * g.profit_ratio[~g.win].mean(), "hours_med": g.hours.median()})


def market() -> pd.DataFrame:
    rows = []
    wins = {**{k: (v[0], v[1]) for k, v in P.windows("nnp").items()}}
    pairs = [p.replace("/", "_") for p in F.trades("ctl15").pair.unique()] + ["BTC_USDT"]
    closes = {p: pd.read_feather(P.DATA / f"{p}-15m.feather").assign(
        date=lambda d: pd.to_datetime(d.date, utc=True)).set_index("date")["close"].astype(float) for p in pairs}
    spans = {"early": (wins["f02"][0], wins["f07"][1]), "late": (wins["f08"][0], wins["f14"][1]),
             "f15": (pd.Timestamp("2026-09-07", tz="UTC"), pd.Timestamp("2026-11-16", tz="UTC"))}
    for era, (a, b) in spans.items():
        daily = pd.concat({p: c[(c.index >= a) & (c.index < b)].resample("1D").last() for p, c in closes.items()}, axis=1)
        r = np.log(daily).diff()
        book = r.drop(columns="BTC_USDT").mean(axis=1)
        days = (b - a).days
        rows.append({"era": era, "days": days, "btc_ret_%": 100 * r.BTC_USDT.sum(), "book_ret_%": 100 * book.sum(),
                     "book_ret_%_per_90d": 100 * book.sum() / days * 90, "book_daily_vol_%": 100 * book.std(),
                     "book_down_day_share": float((book < 0).mean()),
                     "worst_day_%": 100 * book.min()})
    return pd.DataFrame(rows).set_index("era").round(3)


def main() -> int:
    t = load()
    print("== overall\n", t.groupby("era").apply(summary).round(3))
    print("\n== market over each window\n", market())
    print("\n== exit reason\n", t.groupby(["era", "exit_reason"]).apply(summary)[["n", "net5", "per_trade", "win_rate",
                                                                                  "hours_med"]].round(3))
    t["hold"] = pd.cut(t.hours, [0, 2, 6, 12, 24, 1e9], labels=["<2h", "2-6h", "6-12h", "12-24h", ">24h"])
    print("\n== hold time\n", t.groupby(["era", "hold"], observed=True).apply(summary)[["n", "net5", "per_trade",
                                                                                         "win_rate"]].round(3))
    print("\n== cascade days (>= 3 pairs lose same exit day)\n",
          t.groupby(["era", "cascade_day"]).apply(summary)[["n", "net5", "per_trade", "win_rate"]].round(3))
    per_pair = t.pivot_table(index="pair", columns="era", values="net5", aggfunc=["sum", "count", "mean"]).round(2)
    print("\n== per pair\n", per_pair)
    t["bw_q"] = t.groupby("era").bb_width.transform(lambda s: pd.qcut(s, 4, labels=False))
    print("\n== signal bar bb_width / atr_pct_roll (medians) and bb_width quartile within era\n",
          t.groupby("era")[["bb_width", "atr_pct_roll"]].median().round(5))
    print(t.groupby(["era", "bw_q"]).apply(summary)[["n", "net5", "per_trade", "win_rate"]].round(3))
    t["month"] = t.open_date.dt.strftime("%Y-%m")
    print("\n== f15 by month\n", t[t.era == "f15"].groupby("month").apply(summary)[["n", "net5", "per_trade",
                                                                                    "win_rate"]].round(3))
    print("\n== f15 worst days\n", t[t.era == "f15"].groupby("day").agg(n=("net5", "size"), net5=("net5", "sum"),
                                                                       pairs=("pair", "nunique")).nsmallest(8, "net5"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
