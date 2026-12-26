"""105 crowd attention (Wikipedia page views) on HE2+S25+MXVS, stage 1: re-sizing screen
(research/attention/preregistration.json). CPU. Trades, net and measured costs are 103's (research/cost_entry/ce.py).

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.attention.att fetch|check|run
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.anomaly_sizer.sizer import _plan_starts
from research.book_history import bh
from research.cost_entry import ce
from research.cost_entry.ce import ERAS, PERIODS, SEEDS, Net
from research.kraken_mx import mx

HERE = Path(__file__).resolve().parent
OUT, VIEWS = HERE / "out", HERE / "views.csv"
ARTICLE = {"ZEC": "Zcash", "XRP": "XRP Ledger", "SOL": "Solana (blockchain platform)", "LINK": "Chainlink (blockchain oracle)",
           "NEAR": "NEAR (blockchain platform)", "AAVE": "Aave", "AVAX": "Avalanche (blockchain platform)", "LTC": "Litecoin",
           "BCH": "Bitcoin Cash", "DOT": "Polkadot (blockchain platform)"}
ARMS, MINPOOL, NPL, RATIO, MINVIEWS, GROUP = ("SKIP", "TILT"), 50, 200, 1.5, 20, 8
KEY = ["pair", "open_date"]


# ---- page views ---------------------------------------------------------------------------------------------------
def _json(url: str):
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script/1.0"}), timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:                       # no views for this title
                return {}
            if e.code != 429 and e.code < 500:
                raise
        time.sleep(20 * (k + 1))
    raise RuntimeError(f"no answer: {url}")


def fetch() -> int:
    rows = []
    for p, art in ARTICLE.items():
        q = {"action": "query", "format": "json", "prop": "redirects", "rdlimit": "500", "rdnamespace": "0", "titles": art}
        pg = next(iter(_json("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(q))["query"]["pages"].values()))
        assert "missing" not in pg, art
        tot: dict = {}
        titles = [art] + [r["title"] for r in pg.get("redirects", [])]
        for t in titles:
            u = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
            for x in _json(u + urllib.parse.quote(t.replace(" ", "_"), safe="") + "/daily/20211101/20261225").get("items", []):
                tot[x["timestamp"][:8]] = tot.get(x["timestamp"][:8], 0) + x["views"]
            time.sleep(1)
        rows += [(p, d, v) for d, v in sorted(tot.items())]
        print(p, len(titles), "titles", len(tot), "days from", min(tot), "median", int(np.median(list(tot.values()))), flush=True)
    d = pd.DataFrame(rows, columns=["pair", "date", "views"])
    d["date"] = pd.to_datetime(d.date).dt.strftime("%Y-%m-%d")
    d.to_csv(VIEWS, index=False)
    return 0


def views() -> pd.DataFrame:
    d = pd.read_csv(VIEWS, parse_dates=["date"])
    w = d.pivot(index="date", columns="pair", values="views")
    return w.reindex(pd.date_range(w.index[0], w.index[-1]))


def reading(W: pd.DataFrame, pair: pd.Series, when: pd.Series) -> np.ndarray:
    """views on (entry date - 2) over the median of the 6 days before it"""
    med = W.shift(1).rolling(6, min_periods=6).median()
    r = (W / med).where(med >= MINVIEWS)
    day = pd.DatetimeIndex(when).tz_convert("UTC").tz_localize(None).normalize() - pd.Timedelta(days=2)
    return r.to_numpy()[r.index.get_indexer(day), r.columns.get_indexer(pair.str.split("/").str[0])]


# ---- entries of both seeds, once each -----------------------------------------------------------------------------
@lru_cache(1)
def entries() -> pd.DataFrame:
    B = ce.book()
    u = pd.concat([B[s][[*KEY, "fold", "era", "period", "V", "gross"]] for s in SEEDS]).drop_duplicates(KEY)
    u = u.sort_values(["open_date", "pair"]).reset_index(drop=True)
    W = views()
    assert W.index[-1] >= u.open_date.max().tz_localize(None).normalize() - pd.Timedelta(days=2)
    u["a"] = reading(W, u.pair, u.open_date)
    return u


@lru_cache(None)
def mult(arm: str) -> np.ndarray:
    u, st = entries(), _plan_starts()
    if arm == "SKIP":
        return np.where(u.a > RATIO, 0.0, 1.0)
    m = np.ones(len(u))
    for f, ix in u.groupby("fold").indices.items():
        pool = np.sort(u.a[(u.open_date < st[f]) & u.a.notna()].to_numpy())
        if len(pool) >= MINPOOL:
            a = u.a.to_numpy()[ix]
            p = (np.searchsorted(pool, a, "left") + np.searchsorted(pool, a, "right")) / 2 / len(pool)
            m[ix] = np.where(np.isnan(a), 1.0, 0.5 + p)
    return m


@lru_cache(None)
def placebo(arm: str, kind: str, n: int) -> np.ndarray:
    """n x entries; entries without a reading keep their stake"""
    u, m = entries(), mult(arm)
    out = np.tile(m, (n, 1))
    for f, ix in u.groupby("fold").indices.items():
        ix = ix[(u.a.notna() & u.V.notna()).to_numpy()[ix]]
        if len(ix) < 2:
            continue
        for k in range(n):
            g = np.random.default_rng([k, int(f.lstrip("yf")), kind == "rotated"])
            if kind == "rotated":
                out[k, ix] = np.roll(m[ix], int(g.integers(1, len(ix))))
            else:
                o = ix[np.argsort(u.V.to_numpy()[ix], kind="stable")]
                for q in np.array_split(o, max(len(o) // GROUP, 1)):
                    out[k, q] = m[g.permutation(q)]
    return out


@lru_cache(1)
def _wf() -> dict:
    """{seed: (trades of f00-f14, their rows in entries())}"""
    B, ix = ce.book(), pd.MultiIndex.from_frame(entries()[KEY])
    out = {}
    for s in SEEDS:
        t = B[s][B[s].period == "wf"].reset_index(drop=True)
        out[s] = (t, ix.get_indexer(pd.MultiIndex.from_frame(t[KEY])))
    return out


def screen(y: np.ndarray, npl: int) -> dict:
    """rules 1-3 for both arms, given each entry's return before costs (None: the real ones)"""
    res = {}
    N = {s: Net(t, t.gross.to_numpy() if y is None else y[i]) for s, (t, i) in _wf().items()}
    base = {s: N[s].pts(np.ones(len(_wf()[s][0]))) for s in SEEDS}
    gain = lambda s, m: N[s].pts(m[_wf()[s][1]]) - base[s]
    for a in ARMS:
        g = np.array([gain(s, mult(a)) for s in SEEDS])
        r = {"gain": {f"s{s}": dict(zip(ERAS, map(float, g[i].round(2)))) for i, s in enumerate(SEEDS)},
             "rules": {"1_gain": bool((g >= 0.5).all())}}
        for n, kind in ((2, "rotated"), (3, "volatility_matched")):
            pl = np.mean([[gain(s, m) for m in placebo(a, kind, npl)] for s in SEEDS], 0)
            rank = (g.mean(0) > pl + 1e-9).mean(0)
            r[kind] = {"beaten": dict(zip(ERAS, map(float, rank.round(3)))),
                       "p10_p50_p90": {e: [round(float(v), 2) for v in np.percentile(pl[:, i], [10, 50, 90])] for i, e in enumerate(ERAS)}}
            r["rules"][f"{n}_{kind}"] = bool((rank >= 0.9).all())
        r["pass123"] = all(r["rules"].values())
        res[a] = r
    return res


# ---- check --------------------------------------------------------------------------------------------------------
def fake(rho: float, k: int) -> np.ndarray:
    """real returns shuffled across entries, plus a planted signal in attention's rank (high = good, or bad if rho < 0)"""
    u = entries()
    z = u.a.rank(pct=True).fillna(0.5)
    z = ((z - z.mean()) / z.std()).to_numpy()
    y = u.gross.to_numpy()
    return y.mean() + np.sqrt(1 - rho ** 2) * (np.random.default_rng(k).permutation(y) - y.mean()) + rho * y.std() * z


def check() -> int:
    B, u, r = ce.book(), entries(), {}
    err = 0.0
    for s in SEEDS:
        for p in PERIODS:
            t = B[s][B[s].period == p].reset_index(drop=True)
            err = max(err, float(np.abs(Net(t, t.gross.to_numpy())(np.ones(len(t))) - t.net).max() / t.net.abs().max()))
    r["net_error"] = err
    W, bad = views(), 0
    for i in np.random.default_rng(1).choice(len(u), 200, replace=False):
        x = W.copy()
        x[x.index > u.open_date[i].tz_localize(None).normalize() - pd.Timedelta(days=2)] *= 7
        bad += not np.allclose(reading(x, u.pair[[i]], u.open_date[[i]]), u.a[i], equal_nan=True)
    r["readings_changed"] = int(bad)
    wf = u[u.period == "wf"]
    r["entries_with_reading"] = {e: round(float(wf.a[wf.era == e].notna().mean()), 3) for e in ERAS}
    r["reading_by_pair"] = {p: round(float(g.a.notna().mean()), 2) for p, g in wf.groupby("pair")}
    r["spike_share"] = {e: round(float((wf.a[wf.era == e] > RATIO).mean()), 3) for e in ERAS}
    r["mean_multiplier"] = {a: {e: round(float(mult(a)[wf.index[wf.era == e]].mean()), 3) for e in ERAS} for a in ARMS}
    r["pass_rate"] = {}
    for a, sign in (("SKIP", -1), ("TILT", 1)):
        for rho in (0.0, 0.15, 0.30):
            r["pass_rate"][f"{a} {rho}"] = round(float(np.mean([screen(fake(sign * rho, k), 50)[a]["pass123"] for k in range(40)])), 3)
            print(a, rho, r["pass_rate"][f"{a} {rho}"], flush=True)
    pr = r["pass_rate"]
    r["resolved"] = {a: pr[f"{a} 0.3"] >= 0.5 for a in ARMS}
    r["ok"] = {"net": err < 1e-9, "no_later_day_used": bad == 0, "coverage": min(r["entries_with_reading"].values()) >= 0.6,
               "null": max(pr[f"{a} 0.0"] for a in ARMS) <= 0.10, "planted": any(r["resolved"].values())}
    r["PASS"] = all(r["ok"].values())
    OUT.mkdir(exist_ok=True)
    (OUT / "instrument.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0 if r["PASS"] else 1


# ---- run ----------------------------------------------------------------------------------------------------------
def describe() -> dict:
    u, out = entries(), {}
    for e in ERAS:
        d = u[(u.period == "wf") & (u.era == e) & u.a.notna() & u.V.notna()]
        rows = []
        for _, g in d.groupby("fold"):
            if len(g) >= 10:
                a, v, y = g.a.rank(), g.V.rank(), g.gross.rank()
                rows.append((len(g), a.corr(y), v.corr(y), (a - np.polyval(np.polyfit(v, a, 1), v)).corr(y), a.corr(v)))
        w = np.array(rows)
        k = d.a > RATIO
        out[e] = {"entries": len(d), "spikes": int(k.sum()), "mean_return_pct": {"spike": round(100 * float(d.gross[k].mean()), 2), "other": round(100 * float(d.gross[~k].mean()), 2)},
                  "median_volatility_pct": {"spike": round(100 * float(d.V[k].median()), 3), "other": round(100 * float(d.V[~k].median()), 3)},
                  "within_fold_rank_corr": dict(zip(("attention_return", "volatility_return", "attention_return_beyond_volatility", "attention_volatility"),
                                                    map(float, np.average(w[:, 1:], axis=0, weights=w[:, 0]).round(3))))}
    return out


def run() -> int:
    ins = json.loads((OUT / "instrument.json").read_text())
    if not ins["PASS"]:
        print("REFUSED: instrument failed, no P&L read")
        return 1
    B, ix = ce.book(), pd.MultiIndex.from_frame(entries()[KEY])
    M = {k: bh.fit(bh.long(ce._bars(), k).dropna()) for k in ("buy", "sell")}
    doc: dict = {"unit": "points of a 10k wallet per year", "arms": screen(None, NPL), "base": {}, "entries": describe()}
    for a in (None, *ARMS):
        for s in SEEDS:
            m = np.ones(len(B[s])) if a is None else mult(a)[ix.get_indexer(pd.MultiIndex.from_frame(B[s][KEY]))]
            P = {p: (B[s][B[s].period == p].reset_index(drop=True), m[(B[s].period == p).to_numpy()]) for p in PERIODS}
            t, q = P["wf"]
            n = Net(t, t.gross.to_numpy())
            r = {"wf": dict(zip(ERAS, map(float, n.pts(q).round(2)))), "late_measured_cost": ce.measured(t, q, M)}
            for p, rd in (("y22", mx._y22), ("f15", mx._f15)):
                x, z = P[p]
                r[p] = rd(x.assign(net=Net(x, x.gross.to_numpy())(z)))
            if a is None:
                doc["base"][f"s{s}"] = r
                continue
            r["stake_kept"] = {e: round(float((t.stake * q)[t.era == e].sum() / t.stake[t.era == e].sum()), 3) for e in ERAS}
            d = pd.Series(n(q) - n(np.ones(len(t)))).groupby(t.fold).sum()
            r["gain_by_fold"] = {f: round(100 * float(v) / ce.WALLET / ce.YEARS["early" if int(f[1:]) <= 7 else "late"], 2) for f, v in d.items()}
            doc["arms"][a].setdefault("books", {})[f"s{s}"] = r
    for a in ARMS:
        x, b = doc["arms"][a], doc["base"]
        x["rules"]["4_2022_risk"] = all(x["books"][f"s{s}"]["y22"]["risk_met"] for s in SEEDS)
        x["rules"]["5_measured_cost"] = all(x["books"][f"s{s}"]["late_measured_cost"] > b[f"s{s}"]["late_measured_cost"] for s in SEEDS)
        x["verdict"] = "GO" if all(x["rules"].values()) else "NO_GO" if ins["resolved"][a] else "NOT_RESOLVED"
    (OUT / "result.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps(doc, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit({"fetch": fetch, "check": check, "run": run}[sys.argv[1]]())
