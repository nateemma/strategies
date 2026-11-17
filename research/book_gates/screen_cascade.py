"""056s (preregistration_cascade.json): offline screen of a causal cascade half-stake rule on the stake-150 book.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.book_gates.screen_cascade
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.atr_sizer import judge as J
from research.atr_sizer import judge_f15 as F
from research.book_gates.screen_volreg import CUTS, HERE, N_PLACEBO, tag, u, volreg

OUT = HERE / "verdict_cascade.json"
KS = {"K2": 2, "K3": 3}


def prior_losers(t: pd.DataFrame) -> np.ndarray:
    """distinct pairs of the same book that closed at a loss earlier on the entry's UTC day (strictly before open)."""
    o = pd.to_datetime(t.open_date, utc=True).to_numpy()
    c = pd.to_datetime(t.close_date, utc=True)
    los = t[t.profit_abs.astype(float) < 0].assign(c=c[t.profit_abs.astype(float) < 0])
    out = np.zeros(len(t), dtype=int)
    by_day = {d: g for d, g in los.groupby(los.c.dt.floor("D"))}
    for i, (oi, d) in enumerate(zip(o, pd.DatetimeIndex(o).floor("D"))):
        g = by_day.get(d)
        if g is not None:
            out[i] = g.pair[g.c.to_numpy() < oi].nunique()
    return out


def stats(g: pd.DataFrame, hit: np.ndarray, with_placebo: bool) -> dict:
    halved = float(g.net5.sum() - 0.5 * g.net5[hit].sum())
    d = {"n": len(g), "affected_share": round(float(hit.mean()), 4), "net5": round(float(g.net5.sum()), 2),
         "affected_net5": round(float(g.net5[hit].sum()), 2),
         "affected_per_trade": round(float(g.net5[hit].mean()), 3) if hit.any() else None,
         "affected_win_rate": round(float((g.net5[hit] > 0).mean()), 3) if hit.any() else None,
         "halved_book_net5": round(halved, 2)}
    if with_placebo:
        share = float(hit.mean())
        pl = []
        for s in range(N_PLACEBO):
            uu = np.array([u(p, x, 9000 + s) for p, x in zip(g.pair, g.sig)])
            pl.append(float(g.net5.sum() - 0.5 * g.net5[uu < share].sum()))
        pl = np.array(pl)
        d.update(placebo_median=round(float(np.median(pl)), 2), placebo_p95=round(float(np.quantile(pl, .95)), 2),
                 rank_vs_placebo=int((pl >= halved).sum()) + 1)
    return d


def main() -> int:
    vr = volreg()
    books = {"bwf_b150": tag(J.trades("bwf_b150"), vr), "ctl_b150": tag(J.trades("ctl_b150"), vr),
             "bwf15": tag(F.trades("bwf15").assign(era="f15"), vr), "ctl15": tag(F.trades("ctl15").assign(era="f15"), vr)}
    books["bwf_b150_volreg_on"] = books["bwf_b150"][~(books["bwf_b150"].volreg < CUTS["C1"])].reset_index(drop=True)
    for k, t in books.items():
        books[k] = t.assign(k_prior=prior_losers(t))
    doc = {"k_prior_distribution_bwf_b150": books["bwf_b150"].k_prior.value_counts().sort_index().to_dict(), "cuts": {}}
    for c, K in KS.items():
        rec = {"K": K, "books": {}}
        for name, t in books.items():
            rec["books"][name] = {}
            for era, g in t.groupby("era"):
                g = g.reset_index(drop=True)
                rec["books"][name][era] = stats(g, (g.k_prior >= K).to_numpy(),
                                                name in ("bwf_b150", "bwf_b150_volreg_on") and c == "K2")
        if c == "K2":
            p = rec["books"]["bwf_b150"]
            a = all(p[e]["affected_net5"] < 0 for e in ("early", "late"))
            b = (any(p[e]["halved_book_net5"] > p[e]["placebo_p95"] for e in ("early", "late"))
                 and all(p[e]["halved_book_net5"] > p[e]["placebo_median"] for e in ("early", "late")))
            cc = all(0.05 <= p[e]["affected_share"] <= 0.50 for e in ("early", "late"))
            rec.update(a=a, b=b, c=cc, verdict="PASS" if (a and b and cc) else "FAIL")
        doc["cuts"][c] = rec
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps(doc, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
