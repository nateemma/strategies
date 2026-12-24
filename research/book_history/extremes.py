"""102, DESCRIPTIVE after the reading: is the higher cost driven by a few legs outside the volatility the books covered?"""
import numpy as np
import pandas as pd

from research.book_history import bh
from research.exit_bound import xb
from research.kraken_mx import mx
from research.venue_kraken.tiers import YEARS
from research.vol_sizer import vs

b = bh.bars()
M = {s: bh.fit(bh.long(b, s).dropna()) for s in ("buy", "sell")}
vmax = b.V.quantile([0.9, 0.99, 1.0]).to_numpy()
print("V in the book sample: 90 %%, 99 %%, max = %.4f %.4f %.4f" % tuple(vmax))
hv = b[b.V >= vmax[1]]
print("measured sell 600 USD: all %.1f bp, top 10 %% V %.1f, top 1 %% V %.1f" % (b.sell_600.mean(), b[b.V >= vmax[0]].sell_600.mean(), hv.sell_600.mean()))
C = {p: bh.candles(p) for p in bh.PAIRS}
for v, name in ((None, "MX"), ("VS", "MXVS")):
    for s in (1, 2):
        with vs.use(v):
            t = xb._net(mx.BOOK["wf"].format(s=s))
        t = t[t.era == "late"]
        L = []
        for col, side, q in (("open_date", "buy", ~t.entry_first_bar.astype(bool)), ("close_date", "sell", ~t.exit_maker.astype(bool))):
            g = t[q]
            d = pd.DataFrame({"pair": g.pair.str.split("/").str[0], "date": pd.to_datetime(g[col], utc=True), "stake": g.stake.astype(float), "why": g.exit_reason, "side": side})
            for k in ("V", "qv24"):
                d[k] = [C[p][k].iloc[C[p]["T"].searchsorted(x, side="right") - 1] for p, x in zip(d.pair, d.date)]
            d["bp"] = bh.predict(M[side], d)
            d["bp99"] = bh.predict(M[side], d.assign(V=d.V.clip(upper=vmax[1])))
            L.append(d)
        L = pd.concat(L)
        pts = lambda c: round(-float((L.stake * (L[c] - 2) * 1e-4).sum()) / 100 / YEARS["late"], 2)
        usd = L.stake * L.bp * 1e-4
        print(name, s, "legs", len(L), "beyond 99 %% V: %.0f%%, beyond max: %.0f%%" % (100 * (L.V > vmax[1]).mean(), 100 * (L.V > vmax[2]).mean()), "median bp %.1f" % L.bp.median(),
              "| change", pts("bp"), "with V capped at the sample's 99 %", pts("bp99"), "| top 10 legs' share of cost %.0f%%" % (100 * usd.nlargest(10).sum() / usd.sum()),
              "| by side", L.assign(u=usd).groupby("side").u.sum().round(0).to_dict(), "| by pair %", (100 * usd.groupby(L.pair).sum() / usd.sum()).round(0).nlargest(3).to_dict())
