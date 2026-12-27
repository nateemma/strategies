"""112 coin type by BTC's 90-day direction, on coins ranked 31-60 by volume (research/regime_type/preregistration.json).

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.regime_type.rt fetch|check|verdict
"""
from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.crowded_longs import cl
from research.rv_unseen import rv
from research.short_ideas import si
from research.short_side import ss

HERE = Path(__file__).resolve().parent
OUT, MAN, UNI = HERE / "out", HERE / "manifest.json", HERE / "universe.json"
N_PL, H, SPREAD = 200, ("early", "late"), 0.0005


def fetch() -> int:
    u = {m: rv.members(m, skip=30) for m in rv.MONTHS}
    if min(len(v) for v in u.values()) < 30:
        raise SystemExit("REFUSED: fewer than 60 eligible coins in " + str([m for m, v in u.items() if len(v) < 30]))
    seen = json.loads(rv.UNI.read_text())
    assert not any(set(u[m]) & set(seen[m]) for m in u)
    UNI.write_text(json.dumps(u, indent=0) + "\n")
    need = {(s, k) for i, m in enumerate(rv.MONTHS) for s in u[m] for k in rv.MONTHS[i:i + 2]}
    rv.download(need, set(), MAN)
    print(len({s for v in u.values() for s in v}), "coins;", len({s for v in u.values() for s in v} - {s for v in seen.values() for s in v}), "never in 109's lists")
    return 0


@lru_cache(maxsize=None)
def _state() -> tuple[dict, pd.Series]:
    """each month's 30 coins from most to least volatile (90 days before), and each day whether BTC rose over the last 90 closed days"""
    C, _ = rv.days()
    r = np.log(C).diff()
    u = json.loads(UNI.read_text())
    order = {m: r.loc[r.index < m, v].iloc[-90:].std().sort_values(ascending=False).index.tolist() for m, v in u.items()}
    up = (C["BTC"] / C["BTC"].shift(90) > 1)
    up.index = up.index + rv.DAY
    return order, up.reindex(pd.date_range("2022-01-01", "2026-11-30"))


def book(rule: str = "switch", seed: int | None = None, drop: tuple = (), shift: int = 0, eras: tuple | None = None) -> tuple[pd.DataFrame, dict]:
    order, up = _state()
    if drop:
        order = {m: [s for s in v if s not in drop] for m, v in order.items()}
    if shift:
        up = pd.Series(np.roll(up.to_numpy(), shift), up.index)
    if rule == "random":
        order = {m: sorted(v, key=lambda s: hashlib.sha256(f"112|{seed}|{s}".encode()).digest()) for m, v in order.items()}
    first = {"switch": lambda d: up[d], "inverted": lambda d: not up[d], "volatile": lambda d: True, "calm": lambda d: False, "random": lambda d: True}[rule]
    mom, cols = rv._mom(False), rv.market(False, MAN)["ex"].columns

    def w(d: pd.Timestamp) -> pd.Series:
        v = order[d.strftime("%Y-%m")]
        return rv._weights(v[:10] if first(d) else v[-10:], mom.loc[d], seed if rule == "switch" else None)

    parts, coin = [], {}
    for e in eras or si.eras():
        x = rv.run(0, e, sig=cl.table(w, e, cols), man=MAN)
        coin[e] = x.attrs["coin"]
        x.attrs = {}
        parts.append(x)
    d = pd.concat(parts, ignore_index=True)
    d["net"] = d.gross + d.funding - d.turnover * (ss.TAKER + SPREAD)
    return d, coin


def check() -> int:
    order, up = _state()
    D, C = rv.market(False, MAN), rv.days()[0]
    out: dict = {"coins": len({s for v in order.values() for s in v}), "overlap_with_109_or_old_ten_any_month": 0}
    seen = json.loads(rv.UNI.read_text())
    out["overlap_with_109_or_old_ten_any_month"] = sum(len(set(v) & (set(seen[m]) | set(rv.OLD))) for m, v in order.items())
    out["btc_up_share_of_days"] = {e: round(float(up[a:min(z, up.index[-1]) - rv.DAY].mean()), 3) for e, (a, z) in si.eras().items()}
    out["switches"] = int((up.astype(int).diff().abs() > 0).sum())
    bad, zero, n = [], 0, 0
    for rule in ("volatile", "calm"):
        for e in si.eras():
            cols = D["ex"].columns
            mom = rv._mom(False)
            t = cl.table(lambda d, r=rule: rv._weights(order[d.strftime("%Y-%m")][:10] if r == "volatile" else order[d.strftime("%Y-%m")][-10:], mom.loc[d], None), e, cols)
            U = rv.run(0, e, sig=t, man=MAN).attrs["u"]
            for s in U:
                h = U.index[U[s].abs() > 0]
                miss = h[~D["raw"][s].reindex(h).to_numpy()]
                bad += [(s, str(x.date())) for x in miss[C[s].reindex(miss).notna().to_numpy()]]
                live = h[D["raw"][s].reindex(h).to_numpy()]
                n, zero = n + len(live), zero + int((D["fund"][s].reindex(live) == 0).sum())
    out["held_days_without_price"], out["held_days_without_funding_pct"] = bad[:20], round(100 * zero / n, 2)
    j = C.pct_change(fill_method=None)
    mem = {(s, m) for m, v in order.items() for s in v}
    out["daily_moves_over_150pct_or_under_-70pct"] = [(s, str(d.date()), round(float(j.loc[d, s]), 2)) for d, s in j.stack()[lambda v: (v > 1.5) | (v < -.7)].index
                                                       if (s, d.strftime("%Y-%m")) in mem]
    look = 0
    for d in ("2022-06-01", "2024-05-01", "2026-02-01"):
        T = pd.Timestamp(d)
        c = C[C.index < T]
        look += int((c["BTC"].iloc[-1] / c["BTC"].iloc[-91] > 1) != up[T])
        look += int(np.log(c[order[d[:7]]]).diff().iloc[-90:].std().sort_values(ascending=False).index.tolist() != order[d[:7]])
    out["uses_later_data"] = look
    out["pass"] = bool(not out["overlap_with_109_or_old_ten_any_month"] and not bad and out["held_days_without_funding_pct"] <= 2 and look == 0)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 1


def _job(a: tuple) -> dict:
    return ss._pct(book(**a[0], eras=("y22", *H))[0])


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no P&L read")
        return 1
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from research.cash_hurdle.cash import add_floor

    d, coin = book()
    r: dict = {"basis": "%/yr of a 10,000 wallet in the halves, totals for 2022 and f15; Binance USD-M, taker 0.05 %, 5 bp spread, funding", **cl.describe(d, coin)}
    n, yr = r["net"], {**ss.YEARS, "y22": 1.0}

    def all3(p: dict) -> float:
        return sum(p[e] * yr[e] for e in yr) / sum(yr.values())

    r["comparisons"] = {k: ss._pct(book(k)[0]) for k in ("volatile", "calm", "inverted")}
    r["net_without_best_coin"] = ss._pct(book(drop=(r["best_coin"],))[0])
    rng = np.random.default_rng(112)
    sh = [int(x) for x in rng.integers(60, len(_state()[1]) - 60, N_PL)]
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as ex:
        G = {name: pd.DataFrame(list(ex.map(_job, [(a,) for a in args], chunksize=5))) for name, args in
             (("random_lists", [{"rule": "random", "seed": k} for k in range(N_PL)]), ("shifted_regime", [{"shift": k} for k in sh]),
              ("coin_swap", [{"seed": k} for k in range(N_PL)]))}
    r["beaten_pct"] = {k: {**{e: round(100 * float((g[e] < n[e]).mean()), 1) for e in g}, "2022_26": round(100 * float((g.apply(all3, axis=1) < all3(n)).mean()), 1)} for k, g in G.items()}
    r["medians"] = {k: g.median().round(1).to_dict() for k, g in G.items()}
    r["together_half"], r["together_full"] = cl.together(d, .5), cl.together(d, 1.)
    b, cmp = r["beaten_pct"], r["comparisons"]
    c = {"a_halves": all(n[e] > 0 for e in H), "a_2022": n["y22"] > 0, "b_random_lists": min(b["random_lists"][e] for e in H) >= 90,
         "c_switching_helps": all(all3(n) > all3(cmp[k]) for k in ("volatile", "calm")) and b["shifted_regime"]["2022_26"] >= 90,
         "d_coin_swap": min(b["coin_swap"][e] for e in H) >= 90, "e_half_size_together": cl.helps(r["together_half"]),
         "f_without_best_coin": all(r["net_without_best_coin"][e] > 0 for e in H)}
    r["conditions"], r["cash_floor"] = c, add_floor({e: n[e] for e in H}, basis=r["basis"])
    r["verdict"] = "CONFIRMED" if all(c.values()) else "LEANS" if c["a_halves"] and c["c_switching_helps"] else "NOT_CONFIRMED"
    (OUT / "verdict.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(json.dumps(r, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit({"fetch": fetch, "check": check, "verdict": verdict}[sys.argv[1]]())
