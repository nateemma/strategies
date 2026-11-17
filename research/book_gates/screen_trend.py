"""056r (preregistration_trend.json): offline screen of a market-trend entry gate on the stake-150 tgt_raw16 book.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.book_gates.screen_trend
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.atr_sizer import judge as J
from research.atr_sizer import judge_f15 as F
from research.book_gates.screen_volreg import CUTS, HERE, PAIRS, era_stats, longest_run_share, placebo, tag, volreg
from research.clfstudy.data import load_pair

OUT = HERE / "verdict_trend.json"
WINDOWS = {"T7": 672, "T3": 288}


def trend(win: int) -> pd.Series:
    cols = {}
    for p in PAIRS:
        f = load_pair(f"{p}/USDT")
        c = pd.Series(f["close"].astype(float).to_numpy(), index=pd.DatetimeIndex(f["date"]))
        c = c[~c.index.duplicated(keep="last")].sort_index()
        cols[p] = np.log(c / c.shift(win))
    w = pd.DataFrame(cols).sort_index()
    return w.mean(axis=1).where(w.notna().sum(axis=1) >= 6)


def main() -> int:
    vr = volreg()
    base = {"bwf_b150": tag(J.trades("bwf_b150"), vr), "ctl_b150": tag(J.trades("ctl_b150"), vr),
            "bwf15": tag(F.trades("bwf15").assign(era="f15"), vr), "ctl15": tag(F.trades("ctl15").assign(era="f15"), vr)}
    base["bwf_b150_volreg_on"] = base["bwf_b150"][~(base["bwf_b150"].volreg < CUTS["C1"])].reset_index(drop=True)
    ctl = base["ctl_b150"]
    spans = {e: (ctl[ctl.era == e].sig.min(), ctl[ctl.era == e].sig.max()) for e in ("early", "late")}
    doc = {"cuts": {}}
    for c, win in WINDOWS.items():
        tr = trend(win)
        rec = {"window_bars": win, "books": {}}
        for name, t in base.items():
            t = t.assign(trend=tr.reindex(pd.DatetimeIndex(t.sig), method="ffill").to_numpy())
            rec["books"][name] = {}
            for era, g in t.groupby("era"):
                g = g.reset_index(drop=True)
                off = (g.trend < 0).to_numpy()
                pl = placebo(g, float(off.mean())) if name in ("bwf_b150", "bwf_b150_volreg_on") and c == "T7" else None
                rec["books"][name][era] = era_stats(g, off, pl)
            if name == "bwf_b150":
                rec["corr_trend_volreg_over_trades"] = round(float(t[["trend", "volreg"]].corr().iloc[0, 1]), 4)
                rec["joint_off_share"] = round(float(((t.trend < 0) & (t.volreg < CUTS["C1"])).mean()), 4)
        p = rec["books"]["bwf_b150"]
        run = longest_run_share(tr, 0.0, *spans["late"])           # counts bars with trend < 0 (the off state)
        if c == "T7":
            a = all(p[e]["off_net5"] < 0 for e in ("early", "late"))
            b = (any(p[e]["on_net5"] > p[e]["placebo_p95"] for e in ("early", "late"))
                 and all(p[e]["on_net5"] > p[e]["placebo_on_net5_median"] for e in ("early", "late")))
            cc = all(0.10 <= p[e]["off_share"] <= 0.70 for e in ("early", "late"))
            rec.update(a=a, b=b, c=cc, d=run <= 0.8, verdict="PASS" if (a and b and cc and run <= 0.8) else "FAIL")
        rec["late_longest_off_run_share"] = round(run, 4)
        doc["cuts"][c] = rec
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps(doc, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
