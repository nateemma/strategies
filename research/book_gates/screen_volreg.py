"""056q (preregistration_volreg.json): offline screen of 026's volreg gate on the stake-150 tgt_raw16 book.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.book_gates.screen_volreg
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.atr_sizer import judge as J
from research.atr_sizer import judge_f15 as F
from research.clfstudy.data import load_pair
from utils import RegimeState as RS

HERE = Path(__file__).resolve().parent
OUT = HERE / "verdict_volreg.json"
PAIRS = ["ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT"]
CUTS = {"C1": 1.033196702052918, "C2": 1.3658023280926226}
N_PLACEBO = 200


def volreg() -> pd.Series:
    return RS.volreg({p: load_pair(f"{p}/USDT") for p in PAIRS}).sort_index()


def u(pair: str, sig: pd.Timestamp, seed: int) -> float:
    h = hashlib.sha256(f"{seed}|{pair}|{sig.isoformat()}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def tag(t: pd.DataFrame, vr: pd.Series) -> pd.DataFrame:
    sig = pd.to_datetime(t.open_date, utc=True) - pd.Timedelta(minutes=15)
    return t.assign(sig=sig.to_numpy(), volreg=vr.reindex(pd.DatetimeIndex(sig), method="ffill").to_numpy())


def longest_run_share(vr: pd.Series, cut: float, a, b) -> float:
    off = (vr[(vr.index >= a) & (vr.index < b)] < cut).to_numpy()
    if not off.any():
        return 0.0
    runs, cur = [], 0
    for x in off:
        cur = cur + 1 if x else 0
        runs.append(cur)
    return float(max(runs) / off.sum())


def era_stats(g: pd.DataFrame, off: np.ndarray, pl: np.ndarray | None) -> dict:
    d = {"n": len(g), "off_share": round(float(off.mean()), 4), "net5": round(float(g.net5.sum()), 2),
         "off_net5": round(float(g.net5[off].sum()), 2), "on_net5": round(float(g.net5[~off].sum()), 2),
         "off_per_trade": round(float(g.net5[off].mean()), 3) if off.any() else None,
         "on_per_trade": round(float(g.net5[~off].mean()), 3) if (~off).any() else None}
    if pl is not None:
        d.update(placebo_on_net5_median=round(float(np.median(pl)), 2), placebo_p95=round(float(np.quantile(pl, .95)), 2),
                 rank_vs_placebo=int((pl >= d["on_net5"]).sum()) + 1)
    return d


def placebo(g: pd.DataFrame, share: float) -> np.ndarray:
    out = []
    for s in range(N_PLACEBO):
        uu = np.array([u(p, x, 7000 + s) for p, x in zip(g.pair, g.sig)])
        out.append(float(g.net5[uu >= share].sum()))
    return np.array(out)


def main() -> int:
    vr = volreg()
    books = {"bwf_b150": tag(J.trades("bwf_b150"), vr), "ctl_b150": tag(J.trades("ctl_b150"), vr),
             "bwf15": tag(F.trades("bwf15").assign(era="f15"), vr), "ctl15": tag(F.trades("ctl15").assign(era="f15"), vr)}
    spans = {e: (books["ctl_b150"][books["ctl_b150"].era == e].sig.min(), books["ctl_b150"][books["ctl_b150"].era == e].sig.max())
             for e in ("early", "late")}
    doc = {"nan_state_trades": {k: int(v.volreg.isna().sum()) for k, v in books.items()}, "cuts": {}}
    for c, cut in CUTS.items():
        rec = {"cut": cut, "books": {}}
        for name, t in books.items():
            rec["books"][name] = {}
            for era, g in t.groupby("era"):
                g = g.reset_index(drop=True)
                off = (g.volreg < cut).to_numpy()
                pl = placebo(g, float(off.mean())) if name == "bwf_b150" else None
                rec["books"][name][era] = era_stats(g, off, pl)
        p = rec["books"]["bwf_b150"]
        a = all(p[e]["off_net5"] < 0 for e in ("early", "late"))
        b = (any(p[e]["on_net5"] > p[e]["placebo_p95"] for e in ("early", "late"))
             and all(p[e]["on_net5"] > p[e]["placebo_on_net5_median"] for e in ("early", "late")))
        cc = all(0.10 <= p[e]["off_share"] <= 0.70 for e in ("early", "late"))
        run = longest_run_share(vr, cut, *spans["late"])
        rec.update(late_longest_off_run_share=round(run, 4), a=a, b=b, c=cc, d=run <= 0.8,
                   verdict="PASS" if (a and b and cc and run <= 0.8) else "FAIL")
        doc["cuts"][c] = rec
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps(doc, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
