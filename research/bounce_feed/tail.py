"""100, DESCRIPTIVE and after the verdict: did 2022's dips differ in how often they bounced, or in how bad the worst were?"""
import pandas as pd

from research.bounce_feed import bf

x = pd.read_feather(bf.OUT / "dips.feather")
x = x[x.date >= "2018"]
g = x.groupby(x.date.dt.year).r
print(pd.DataFrame({"dips": g.size(), "bounced_pct": 100 * g.apply(lambda r: (r > 0.017).mean()), "mean_bp": 1e4 * g.mean(),
                    "loss_when_not_pct": 100 * g.apply(lambda r: r[r <= 0.017].mean()), "worse_than_10_pct": 100 * g.apply(lambda r: (r < -0.10).mean())}).round(1).to_string())
S, books, bear = bf._ctx()
for k in ("y2022", "wf", "f15"):
    t = books[1][k]
    r = S.P.net(t).net / t.stake_amount
    e = t.era if k == "wf" else pd.Series(k, index=t.index)
    for n, v in r.groupby(e):
        print("HE2 seed 1", n, "trades", len(v), "winners %.0f%%" % (100 * (v > 0).mean()), "mean win %.1f%%" % (100 * v[v > 0].mean()),
              "mean loss %.1f%%" % (100 * v[v <= 0].mean()), "worse than -10%%: %.1f%%" % (100 * (v < -0.10).mean()),
              "their share of net loss points %.1f" % (100 * (t.profit_abs[v.index][v < -0.10].sum()) / 1e4))
