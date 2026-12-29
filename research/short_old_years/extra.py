"""119, after the verdict, reported only: more random timings, and how often long and short want the same coin

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.short_old_years.extra
"""
import json

import numpy as np
import pandas as pd

from research.short_old_years import soy
from research.short_side import ss
from research.short_unseen import su


def clash() -> dict:
    """117's shorts on its ten coins against the long book's trades (one open trade per pair in freqtrade)"""
    out = {}
    for seed in (1, 2):
        T = [(p, ss.RO.M1.trades(ss.RO.B.rid("he2s25", p, seed))) for p in ("wf", "y22")]
        L = pd.concat([t.assign(era=t.era if p == "wf" else "y22", coin=t.pair.str.split("/").str[0]) for p, t in T], ignore_index=True)
        lo, lc = (pd.to_datetime(L[c], utc=True).dt.tz_localize(None) for c in ("open_date", "close_date"))
        r, met = [], []
        for c in su.CLOCKS:
            G = su.grid(c, True)
            busy = np.zeros(G["live"].shape, bool)                                # a long is open on this coin at this time
            for k, (coin, o, z) in enumerate(zip(L.coin, lo, lc)):
                busy[G["t"].searchsorted(o):G["t"].searchsorted(z), G["names"].index(coin)] = True
            for how, g in (("alone", G), ("waits_for_long", {**G, "live": G["live"] & ~busy})):
                r.append(su.table(g).assign(how=how, long_open=lambda d: busy[G["t"].get_indexer(d.open), [G["names"].index(x) for x in d.coin]]))
            for coin, g in r[-2].groupby("coin"):                                  # longs that would open while a short is held
                m = L.coin == coin
                o = lo[m].to_numpy()
                met += L.era[m][((o > g.open.to_numpy()[:, None]) & (o < g.close.to_numpy()[:, None])).any(axis=0)].tolist()
        d = pd.concat(r)
        A, B = (d[d.how == h] for h in ("alone", "waits_for_long"))
        out[f"seed_{seed}"] = {e: {"shorts_alone_pct_yr": round(9 * float(A.y[A.era == e].sum()) / n / 4, 1), "shorts_waiting_for_longs_pct_yr": round(9 * float(B.y[B.era == e].sum()) / n / 4, 1),
                                   "shorts_with_a_long_open_pct": round(100 * float(A.long_open[A.era == e].mean()), 1), "longs": int((L.era == e).sum()),
                                   "longs_opening_while_a_short_alone_is_held_pct": round(25 * met.count(e) / max(1, (L.era == e).sum()), 1)} for e, (_, _, n) in su.ERA.items() if e != "f15"}
    return out


def main() -> None:
    r = {"clash": clash()}
    soy.use_own_files()
    n, G, out = soy.yr(soy.everything()), [soy.grid(c, soy.UNI, soy.ERA) for c in soy.CLOCKS], {e: [] for e in soy.ERA}
    for e in soy.ERA:                                                             # every possible whole-day shift, not a sample
        days = int((G[0]["era"] == e).sum()) // 6
        for k in range(max(5, days // 20), days - max(5, days // 20)):
            out[e].append(sum(9 * float((np.where(su.trades(q, {e: k})[0], q["y"], 0).sum(axis=1) / q["books"])[q["era"] == e].sum()) for q in G) / 4)
    a, b = (np.array(out[e]) for e in soy.ERA)
    both = (a[:, None] + b[None, :]).ravel() / soy.ALL
    r["every_shift"] = {"2020": round(100 * float((a / soy.ERA["2020"][2] < n["2020"]).mean()), 1), "2021": round(100 * float((b / soy.ERA["2021"][2] < n["2021"]).mean()), 1),
                        "both": round(100 * float((both < n["both"]).mean()), 1), "pairs_of_shifts": len(both), "median_both": round(float(np.median(both)), 1)}
    (soy.OUT / "extra.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
