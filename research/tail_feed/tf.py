"""101 regime feed on loss size (research/tail_feed/preregistration.json)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.tail_feed.tf dips|check|run
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.bounce_feed import bf

HERE = bf.STRAT / "research" / "tail_feed"
OUT = HERE / "out"
W, BIG = (7, 30, 90), -0.10
DAYS = pd.date_range("2018-01-01", "2026-12-06", tz="UTC")


def dips() -> int:
    """100's dips plus V at the signal bar"""
    x, out = pd.read_feather(bf.OUT / "dips.feather"), []
    for sym, g in x.groupby("sym"):
        d = bf._load(sym)
        v = np.log(d.close).diff().rolling(64).std()
        i = pd.Index(d.date).get_indexer(g.date) - 1                 # signal bar = the bar before the entry
        o, h, c = d.open.to_numpy(), d.high.to_numpy(), d.close.to_numpy()
        r2 = [(bf.TP if h[k + 1: k + 97].max() >= o[k + 1] * (1 + bf.TP) else c[k + 96] / o[k + 1] - 1) - bf.COST for k in i]
        out.append(g.assign(V=v.to_numpy()[i], r2=r2))
    x = pd.concat(out).sort_values(["date", "sym"], ignore_index=True)
    x.to_feather(OUT / "dips_v.feather")
    print("dips", len(x))
    return 0


def _x() -> pd.DataFrame:
    x = pd.read_feather(OUT / "dips_v.feather")
    return x.assign(big=(x.r < BIG).astype(float), day=x.date.dt.floor("1D"))


def feed(x: pd.DataFrame, col: str, w: int) -> pd.Series:
    """mean of daily means over dips entered in [D-1-w, D-1) (100's timing); NaN if fewer than 5 dips"""
    return bf.feed(x[["date"]].assign(r=x[col]), w, DAYS)


def high(f: pd.Series) -> pd.Series:
    """1 / 0 against the median of earlier values; NaN when it cannot be judged"""
    m = f.expanding(min_periods=180).median().shift(1)
    return (f > m).astype(float).where(f.notna() & m.notna())


def check() -> int:
    x, ref = _x(), pd.read_feather(bf.OUT / "dips.feather")
    rng = np.random.default_rng(1)
    err = []
    f = feed(x, "big", 30)
    for D in rng.choice(DAYS[200:], 50, replace=False):
        D = pd.Timestamp(D, tz="UTC") if pd.Timestamp(D).tz is None else pd.Timestamp(D)
        s = x[(x.date < D - pd.Timedelta(hours=24)) & (x.date >= D - pd.Timedelta(days=31))]
        v = s.groupby(s.date.dt.date).big.mean().mean() if len(s) >= 5 else np.nan
        err.append(0.0 if np.isnan(v) and np.isnan(f[D]) else abs(v - f[D]))
    r = {"dips": len(x), "stored": len(ref), "outcome_max_diff": float((x.r - x.r2).abs().max()),
         "V_finite": round(float(np.isfinite(x.V).mean()), 4), "feed_max_diff": float(np.max(err))}
    r["PASS"] = bool(len(x) == len(ref) and r["outcome_max_diff"] < 1e-9 and r["V_finite"] >= 0.99 and r["feed_max_diff"] < 1e-9)
    (OUT / "instrument.json").write_text(json.dumps(r, indent=1) + "\n")
    print(r)
    return 0


def split(x: pd.DataFrame, h: pd.Series, cuts, a: str, b: str, n: int = 5000) -> dict:
    """big-loss share on HIGH minus LOW days, raw and inside thirds of V, with a 30-day block bootstrap"""
    x = x[(x.date >= pd.Timestamp(a, tz="UTC")) & (x.date < pd.Timestamp(b, tz="UTC") + pd.Timedelta(days=1))]
    x = x.assign(h=x.day.map(h), k=np.digitize(x.V, cuts)).dropna(subset=["h"])
    if x.h.nunique() < 2:
        return {}
    blk = lambda d: (d - x.day.min()).dt.days // 30
    nb = int(blk(x.day).max()) + 1
    idx = np.random.default_rng(0).integers(0, nb, (n, nb))

    def diff(sub):
        g = sub.groupby(["day", "h"]).big.mean().reset_index()
        m = np.zeros((nb, 4))
        for c, v in ((0, 1.0), (2, 0.0)):
            q = g[g.h == v]
            np.add.at(m[:, c], blk(q.day), q.big)
            np.add.at(m[:, c + 1], blk(q.day), 1)
        s, z = m.sum(0), m[idx].sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return s[0] / s[1] - s[2] / s[3], z[:, 0] / z[:, 1] - z[:, 2] / z[:, 3]

    raw, br = diff(x)
    parts = [diff(x[x.k == k]) for k in range(3)]
    bw = np.mean([p[1] for p in parts], axis=0)
    pc = lambda v: round(100 * float(v), 2)
    dm = x.groupby(["day", "h"]).r.mean().reset_index().groupby("h").r.mean()
    sh = x.groupby(["day", "h"]).big.mean().reset_index().groupby("h").big.mean()
    return {"high_day_share": round(float(x.groupby("day").h.first().mean()), 3), "big_pct_high": pc(sh[1.0]), "big_pct_low": pc(sh[0.0]),
            "raw": pc(raw), "raw_lo90": pc(np.nanquantile(br, 0.1)), "within_V": pc(np.mean([p[0] for p in parts])),
            "within_V_lo90": pc(np.nanquantile(bw, 0.1)), "mean_bp_high": round(1e4 * dm[1.0], 1), "mean_bp_low": round(1e4 * dm[0.0], 1)}


def step_b(h: pd.Series) -> dict:
    from research.exit_bound import xb
    from research.kraken_mx import mx
    from research.vol_sizer import vs

    S, books, bear = bf._ctx()
    allb = DAYS[DAYS >= "2022-01-01"]
    H = h.reindex(allb).fillna(1.0).to_numpy() > 0
    shifts = np.random.default_rng(0).integers(60, len(allb) - 60, 200)
    dset = lambda v: {d.date() for d in allb[v]}
    cal = json.loads((bf.STRAT / "research/regime_switch/out/screen.json").read_text())["s25_calibration"]
    tot, res = lambda e: e["y2022"] + e["early"] + e["late"], {"ADD": {}, "SWITCH": {}}
    for s in (1, 2):
        with vs.use("VS"):
            n = {p: xb._net(mx.BOOK[p].format(s=s)) for p in ("wf", "y22", "f15")}

        def add(hs):
            q = {p: t.assign(net=t.net * np.where(t.open_date.dt.date.isin(hs), 0.5, 1.0)) for p, t in n.items()}
            y = mx._y22(q["y22"])
            return {"y2022": y["y2022"], "dd2022": y["chained_dd"], **mx._pct(q["wf"]), "f15_total": mx._f15(q["f15"])["total_pct"]}

        def sw(hs):
            return S._est(books[s], {q: t.open_date.dt.date.isin(hs) & t.open_date.dt.date.isin(bear) for q, t in books[s].items()})

        gap = cal[str(s)]["estimate"]["y2022"] - cal[str(s)]["actual"]["y2022"]
        for arm, fn, ref in (("ADD", add, add(set())), ("SWITCH", sw, bf._s25("", s, S, books, bear))):
            e = fn(dset(H))
            if arm == "ADD":
                rule = {"early": e["early"] > ref["early"], "late": e["late"] > ref["late"], "2022": e["y2022"] >= ref["y2022"],
                        "f15": e["f15_total"] >= ref["f15_total"] - 0.25}
            else:
                rule = {"risk": e["y2022"] - gap >= -15 and e["dd2022"] <= 25, "late": e["late"] >= ref["late"] + 1,
                        "early": e["early"] >= ref["early"] - 0.25, "f15": e["f15_total"] >= ref["f15_total"] - 0.25}
            pl = [tot(fn(dset(np.roll(H, int(k))))) for k in shifts]
            r = {"estimate": e, "comparator": ref, "rule": rule, "placebo_share_below": round(float(np.mean(np.array(pl) < tot(e))), 3)}
            r["ok"] = bool(all(rule.values()) and r["placebo_share_below"] >= 0.9)
            res[arm][s] = r
            print(arm, s, r)
    return res


def run() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["PASS"]:
        print("REFUSED: instrument")
        return 1
    from research.regime_switch import screen  # noqa: F401  (sets the BTC file that covers f15; must come first)
    import _crash_hold as CH

    x = _x()
    cuts = np.quantile(x.V[(x.date >= "2018-01-01") & (x.date < "2022-01-01")], [1 / 3, 2 / 3])
    hs = {f"big_{w}": high(feed(x, "big", w)) for w in W} | {f"V_{w}": high(feed(x, "V", w)) for w in W}
    bear = CH.bear_sets()["sma200"]
    hs["sma200"] = pd.Series([float(d.date() in bear) for d in DAYS], index=DAYS)
    per = {"2018-2021": ("2018-01-01", "2021-12-31"), "2022-2026": ("2022-01-01", "2026-09-30"), "2023-2026": ("2023-01-01", "2026-09-30")}
    A = {k: {p: split(x, h, cuts, *ab) for p, ab in per.items()} for k, h in hs.items()}
    for k in A:
        for p in per:
            print(k, p, A[k][p])
    w = max(W, key=lambda k: A[f"big_{k}"]["2018-2021"]["raw"])
    c = A[f"big_{w}"]
    ok = bool(c["2022-2026"]["raw_lo90"] > 0 and c["2022-2026"]["within_V_lo90"] > 0 and c["2023-2026"]["raw"] > 0)
    yr = {int(y): round(float(g.mean()), 3) for y, g in hs[f"big_{w}"].groupby(DAYS.year) if g.notna().any()}
    doc = {"A": A, "chosen_w": w, "A_confirmed": ok, "high_share_by_year": yr, "B": None}
    print("chosen", w, "confirmed", ok, "HIGH share by year", yr)
    if ok:
        doc["B"] = step_b(hs[f"big_{w}"])
        p = [a for a, r in doc["B"].items() if all(r[s]["ok"] for s in (1, 2))]
        doc["verdict"] = "PASS " + ",".join(p) if p else "PREDICTABLE_NOT_USEFUL"
    else:
        doc["verdict"] = "NOT_PREDICTABLE"
    print("VERDICT", doc["verdict"])
    (OUT / "result.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(bf.STRAT / "utils")]
    sys.exit({"dips": dips, "check": check, "run": run}[sys.argv[1]]())
