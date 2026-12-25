"""103 cost-aware entries on HE2+S25+MXVS, stage 1: re-sizing screen (research/cost_entry/preregistration.json). CPU.

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.cost_entry.ce check|run
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from research.anomaly_sizer.sizer import _plan_starts
from research.book_history import bh
from research.exit_bound import xb
from research.kraken_mx import mx
from research.venue_kraken.tiers import BT_FEE, FEES, SPREAD, YEARS
from research.vol_sizer import vs

OUT = Path(__file__).resolve().parent / "out"
X = ["lV", "r16h", "r1", "vburst", "lqv24", "mkt16h", "disagree"]
ARMS, ERAS, SEEDS, PERIODS = ("SKIP", "SHRINK"), ("early", "late"), (1, 2), ("y22", "wf", "f15")
MINPOOL, NPL, WALLET = 50, 200, 10000.0
MIN_USD = np.array([t["min_usd"] for t in FEES], float)
FEE = {k: np.array([t[k] for t in FEES], float) / 100 for k in ("maker", "taker")}
assert (np.diff(MIN_USD) > 0).all()


# ---- inputs -----------------------------------------------------------------------------------------------------
def raw(p: str) -> pd.DataFrame:
    a = pd.read_feather(bh.DATA / "kraken_priced" / f"{p}_USDT-15m.feather")
    b = pd.read_feather(bh.DATA / "kraken_f15" / f"{p}_USDT-15m.feather")
    return pd.concat([a, b[b.date > a.date.iloc[-1]]], ignore_index=True)[["date", "close", "volume"]]


def feats(R: dict) -> dict:
    """per pair, indexed by the time T at which the bar has closed"""
    F = {}
    for p, d in R.items():
        lc, qv = np.log(d.close), d.close * d.volume
        F[p] = pd.DataFrame({"V": lc.diff().rolling(64).std(), "r16h": lc.diff(64), "r1": lc.diff(),
                             "vburst": np.log(qv.clip(lower=1)) - np.log(qv.clip(lower=1)).rolling(64).median(),
                             "qv24": qv.rolling(96).sum()}).set_index(pd.DatetimeIndex(d.date + pd.Timedelta(minutes=15)).as_unit("ns"))
    m = pd.concat([f.r16h for f in F.values()], axis=1).mean(axis=1)
    for f in F.values():
        f["mkt16h"] = m.reindex(f.index)
        f["lV"], f["lqv24"] = np.log(f.V.clip(lower=1e-5)), np.log(f.qv24.clip(lower=1))
    return F


def at(F: dict, t: pd.DataFrame, col: str) -> pd.DataFrame:
    """state of the last bar closed at or before t[col]; missing if that bar is more than 15 minutes old"""
    out = pd.DataFrame(np.nan, index=t.index, columns=["V", "qv24", *X[:-1]])
    for p, g in t.groupby(t.pair.str.split("/").str[0]):
        q = pd.DatetimeIndex(g[col]).as_unit("ns")
        i = F[p].index.searchsorted(q, side="right") - 1
        v = F[p][out.columns].to_numpy()[i]
        v[(q - F[p].index[i]) >= pd.Timedelta(minutes=15)] = np.nan
        out.loc[g.index] = v
    return out


@lru_cache(1)
def book() -> dict:
    """{seed: trades of all periods with inputs and the return before costs}"""
    F, B = feats({p: raw(p) for p in bh.PAIRS}), {}
    for s in SEEDS:
        ts = []
        for p in PERIODS:
            with vs.use("VS"):
                t = xb._net(mx.BOOK[p].format(s=s)).assign(period=p)
            ts.append(t.assign(fold=("y" if p == "y22" else "") + t.fold_id))
        t = pd.concat(ts, ignore_index=True)
        t = pd.concat([t, at(F, t, "open_date")], axis=1)
        t["disagree"] = t.enter_tag.str.endswith("disagree").astype(float)
        t["gross"] = t.profit_abs / t.stake + 2 * BT_FEE
        ex = at(F, t, "close_date")
        t["xV"], t["xqv24"] = ex.V, ex.qv24
        B[s] = t.sort_values(["open_date", "pair"]).reset_index(drop=True)
    return B


# ---- decision ---------------------------------------------------------------------------------------------------
@lru_cache(1)
def _bars() -> pd.DataFrame:
    return bh.bars()


def _blind(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(pair="-", date=pd.Timestamp("2025-01-01", tz="UTC"))      # no pair or year term


@lru_cache(None)
def cost_model(start: pd.Timestamp):
    b = _bars()
    b = b[b.date < start.normalize()]
    if b.date.dt.date.nunique() < 3:
        return None
    return {k: bh.fit(_blind(bh.long(b, k).dropna())) for k in ("buy", "sell")} | {"last": b.date.max(), "vmax": float(b.V.max())}


def impact(g: pd.DataFrame, start) -> tuple:
    m = cost_model(start)
    if m is None:
        return np.full(len(g), SPREAD), np.full(len(g), SPREAD)
    d = _blind(pd.DataFrame({"V": g.V.clip(upper=m["vmax"]), "qv24": g.qv24, "stake": g.stake}).fillna({"V": 0.004, "qv24": 1e6}))
    return bh.predict(m["buy"], d) * 1e-4, bh.predict(m["sell"], d) * 1e-4


def plan(t: pd.DataFrame, y: np.ndarray, cols: list) -> pd.DataFrame:
    """expected move (rhat) and expected cost per trade, from trades closed before its fold; NaN = no decision"""
    st, out = _plan_starts(), pd.DataFrame(np.nan, index=t.index, columns=["rhat", "cost"])
    ok = t[X].notna().all(axis=1).to_numpy()
    for f, g in t.groupby("fold"):
        P = ok & (t.close_date < st[f]).to_numpy()
        ix = g.index[ok[g.index]]
        if P.sum() < MINPOOL or not len(ix):
            continue
        A = t.loc[P, cols].to_numpy(float)
        mu, sd = A.mean(0), A.std(0) + 1e-12
        z = lambda a: np.clip((a - mu) / sd, -3, 3)
        m = RidgeCV(alphas=(10, 100, 1000, 10000)).fit(z(A), y[P])
        out.loc[ix, "rhat"] = m.predict(z(t.loc[ix, cols].to_numpy(float)))
        h = t.loc[ix]
        te, tx = 1 - t.entry_first_bar[P].astype(float).mean(), 1 - t.exit_maker[P].astype(float).mean()
        ce, cx = impact(h, st[f])
        out.loc[ix, "cost"] = te * (h.f_taker + ce) + (1 - te) * h.f_maker + tx * (h.f_taker + cx) + (1 - tx) * h.f_maker
    return out


def mult(d: pd.DataFrame, arm: str) -> np.ndarray:
    m = (d.rhat >= d.cost).astype(float) if arm == "SKIP" else (d.rhat / (2 * d.cost)).clip(0, 1)
    return np.where(d.rhat.isna(), 1.0, m)


# ---- readout ----------------------------------------------------------------------------------------------------
class Net:
    """fast Kraken net of one period's book at stake x m, fees re-tiered on the resized volume"""
    def __init__(self, t: pd.DataFrame, y: np.ndarray):
        o = pd.to_datetime(t.open_date, utc=True)
        mo = (o.dt.year * 12 + o.dt.month).to_numpy()
        self.mo, self.y, self.S = mo - mo.min(), y, t.stake.to_numpy(float)
        self.em, self.xm = t.entry_first_bar.astype(bool).to_numpy(), t.exit_maker.astype(bool).to_numpy()
        self.era = {e: (t.era == e).to_numpy() for e in ERAS}

    def __call__(self, m: np.ndarray) -> np.ndarray:
        s = self.S * m
        v = np.bincount(self.mo, 2 * s)
        k = (np.searchsorted(MIN_USD, np.r_[v[0], v[:-1]], side="right") - 1)[self.mo]
        fm, ft = FEE["maker"][k], FEE["taker"][k]
        fee = np.where(self.em, fm, ft + SPREAD) + np.where(self.xm, fm, ft + SPREAD)
        return s * (self.y - fee)

    def pts(self, m: np.ndarray) -> np.ndarray:
        n = self(m)
        return np.array([100 * n[self.era[e]].sum() / WALLET / YEARS[e] for e in ERAS])


def rotate(m: np.ndarray, folds: list, k: int) -> np.ndarray:
    out = m.copy()
    for f, ix in folds:
        if len(ix) > 1:
            u = np.random.default_rng([k, int(f[1:])]).random()
            out[ix] = np.roll(m[ix], 1 + int(u * (len(ix) - 1)))
    return out


def screen(Y: dict, npl: int) -> dict:
    """rules 1-3 for both arms, given each seed's return before costs"""
    B, res, keep = book(), {}, {}
    D = {(s, c): plan(B[s], Y[s], X if c == "full" else ["lV"]) for s in SEEDS for c in ("full", "VO")}
    for a in ARMS:
        g, vo, pl = [], [], []
        for s in SEEDS:
            w = (B[s].period == "wf").to_numpy()
            t = B[s][w].reset_index(drop=True)
            N, folds = Net(t, Y[s][w]), sorted(t.groupby("fold").indices.items())
            b, m = N.pts(np.ones(len(t))), mult(D[(s, "full")], a)
            keep[(s, a)] = m
            g.append(N.pts(m[w]) - b)
            vo.append(N.pts(mult(D[(s, "VO")], a)[w]) - b)
            pl.append([N.pts(rotate(m[w], folds, k)) - b for k in range(npl)])
        g, vo, pl = np.array(g), np.mean(vo, 0), np.mean(pl, 0)
        rank = (g.mean(0) > pl + 1e-9).mean(0)
        rules = {"1_gain": bool((g >= 0.5).all()), "2_placebos": bool((rank >= 0.9).all()), "3_beyond_volatility": bool((g.mean(0) > vo).all())}
        res[a] = {"gain": {f"s{s}": dict(zip(ERAS, map(float, g[i].round(2)))) for i, s in enumerate(SEEDS)},
                  "VO_gain": dict(zip(ERAS, map(float, vo.round(2)))), "beats_placebos": dict(zip(ERAS, map(float, rank.round(3)))),
                  "placebo_p10_p50_p90": {e: [round(float(v), 2) for v in np.percentile(pl[:, i], [10, 50, 90])] for i, e in enumerate(ERAS)},
                  "rules": rules, "pass123": all(rules.values())}
    return {"arms": res, "m": keep, "D": D}


# ---- check ------------------------------------------------------------------------------------------------------
def fake(rho: float, k: int) -> dict:
    """made-up returns: real ones shuffled across trades (same draw for an entry both seeds share) plus a planted signal"""
    B = book()
    u = pd.concat([B[s][["pair", "open_date", "gross", *X]] for s in SEEDS]).drop_duplicates(["pair", "open_date"]).reset_index(drop=True)
    z = u[["r16h", "vburst"]].fillna(0)
    z = ((z - z.mean()) / z.std()).clip(-3, 3).sum(axis=1)
    z = (z - z.mean()) / z.std()
    y = u.gross.mean() + np.sqrt(1 - rho ** 2) * (np.random.default_rng(k).permutation(u.gross) - u.gross.mean()) + rho * u.gross.std() * z
    y = pd.Series(y.to_numpy(), index=pd.MultiIndex.from_frame(u[["pair", "open_date"]]))
    return {s: y.reindex(pd.MultiIndex.from_frame(B[s][["pair", "open_date"]])).to_numpy() for s in SEEDS}


def check() -> int:
    B, r, st = book(), {}, _plan_starts()
    err = 0.0
    for s in SEEDS:
        for p in PERIODS:
            t = B[s][B[s].period == p].reset_index(drop=True)
            err = max(err, float(np.abs(Net(t, t.gross.to_numpy())(np.ones(len(t))) - t.net).max() / t.net.abs().max()))
    r["net_error"] = err
    R, bad = {p: raw(p) for p in bh.PAIRS}, 0
    t = B[1].iloc[np.random.default_rng(1).choice(len(B[1]), 60, replace=False)]
    for i in t.index:
        o, base = t.open_date[i], t.loc[[i], ["V", "qv24", *X[:-1]]].to_numpy()
        lo = o - pd.Timedelta(days=5)
        q = {p: d[(d.date >= lo) & (d.date <= o + pd.Timedelta(days=1))].reset_index(drop=True) for p, d in R.items()}
        cut = {p: d[d.date + pd.Timedelta(minutes=15) <= o].reset_index(drop=True) for p, d in q.items()}
        wild = {p: d.assign(close=np.where(d.date + pd.Timedelta(minutes=15) <= o, d.close, 7 * d.close), volume=np.where(d.date + pd.Timedelta(minutes=15) <= o, d.volume, 9 * d.volume)) for p, d in q.items()}
        for v in (cut, wild):
            bad += not np.allclose(at(feats(v), t.loc[[i]], "open_date").to_numpy(), base, equal_nan=True, rtol=1e-6, atol=1e-9)
    r["inputs_changed"] = int(bad)
    r["missing_inputs"] = {f"s{s}": int(B[s][X].isna().any(axis=1).sum()) for s in SEEDS}
    cm = {f: cost_model(st[f]) for f in st}
    r["order_book_days_from"] = min((f for f, m in cm.items() if m), key=lambda f: st[f])
    r["order_book_leak"] = [f for f, m in cm.items() if m and m["last"] >= st[f]]
    c = pd.concat([plan(B[s], B[s].gross.to_numpy(), X).cost for s in SEEDS])      # amendment 1; no outcome is printed
    r["expected_cost_pct_range"] = [round(100 * float(c.min()), 3), round(100 * float(c.max()), 3)]
    r["pass_rate"] = {}
    for rho in (0.0, 0.15, 0.30):
        z = [screen(fake(rho, k), 50)["arms"] for k in range(40)]
        r["pass_rate"][str(rho)] = {a: round(float(np.mean([x[a]["pass123"] for x in z])), 3) for a in ARMS}
        print(rho, r["pass_rate"][str(rho)], flush=True)
    pr = r["pass_rate"]
    r["ok"] = {"net": err < 1e-9, "inputs": bad == 0, "leak": not r["order_book_leak"], "cost": 0.2 <= r["expected_cost_pct_range"][0] and r["expected_cost_pct_range"][1] <= 2, "null": max(pr["0.0"].values()) <= 0.10, "planted": max(pr["0.3"].values()) >= 0.5}
    r["PASS"] = all(r["ok"].values())
    (OUT / "instrument.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0


# ---- run --------------------------------------------------------------------------------------------------------
def measured(t: pd.DataFrame, m: np.ndarray, M: dict) -> float:
    """late %/yr with taker legs charged 102's measured cost in place of 2 bp"""
    n = Net(t, t.gross.to_numpy())(m)
    s = t.stake * m
    for side, col, v, q, taker in (("buy", "open_date", "V", "qv24", ~t.entry_first_bar.astype(bool)), ("sell", "close_date", "xV", "xqv24", ~t.exit_maker.astype(bool))):
        k = (taker & (t.era == "late") & (s > 0)).to_numpy()
        d = pd.DataFrame({"pair": t.pair.str.split("/").str[0], "date": t[col], "V": t[v], "qv24": t[q], "stake": s})[k]
        n[k] += s[k] * SPREAD - s[k] * 1e-4 * bh.predict(M[side], d)
    return round(100 * float(n[(t.era == "late").to_numpy()].sum()) / WALLET / YEARS["late"], 2)


def within(t: pd.DataFrame, rhat: pd.Series) -> dict:
    """post-hoc (amendment 1): rank correlations with the realised return inside each fold, weighted by trades"""
    out = {}
    for e in ERAS:
        rows = []
        for _, ix in t[(t.period == "wf") & (t.era == e) & rhat.notna()].groupby("fold").groups.items():
            if len(ix) < 10 or rhat[ix].nunique() < 3:
                continue
            a, v, y = rhat[ix].rank(), t.V[ix].rank(), t.gross[ix].rank()
            res = a - np.polyval(np.polyfit(v, a, 1), v)
            rows.append((len(ix), a.corr(y), v.corr(y), res.corr(y)))
        w = np.array(rows)
        out[e] = dict(zip(("expected_move", "volatility", "expected_move_beyond_volatility"), map(float, np.average(w[:, 1:], axis=0, weights=w[:, 0]).round(3))), folds=len(w), trades=int(w[:, 0].sum()))
    return out


def run() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["PASS"]:
        print("REFUSED: instrument failed, no P&L read")
        return 1
    B = book()
    S = screen({s: B[s].gross.to_numpy() for s in SEEDS}, NPL)
    M = {k: bh.fit(bh.long(_bars(), k).dropna()) for k in ("buy", "sell")}
    doc: dict = {"unit": "points of a 10k wallet per year", "arms": S["arms"], "base": {}, "forecast": {}}
    for s in SEEDS:
        t, d = B[s], S["D"][(s, "full")]
        doc["forecast"][f"s{s}"] = {e: {"rank_corr": round(float(d.rhat[k].corr(t.gross[k], method="spearman")), 3), "expected_pct": round(100 * float(d.rhat[k].mean()), 2),
                                        "realised_pct": round(100 * float(t.gross[k].mean()), 2), "cost_pct": round(100 * float(d.cost[k].mean()), 2)}
                                    for e, k in {**{e: (t.period == "wf") & (t.era == e) & d.rhat.notna() for e in ERAS}, "f15": (t.period == "f15") & d.rhat.notna()}.items()}
    doc["within_fold"] = {f"s{s}": within(B[s], S["D"][(s, "full")].rhat) for s in SEEDS}
    for a in (None, *ARMS):
        for s in SEEDS:
            m = np.ones(len(B[s])) if a is None else S["m"][(s, a)]
            P = {p: (B[s][(B[s].period == p)].reset_index(drop=True), m[(B[s].period == p).to_numpy()]) for p in PERIODS}
            t, q = P["wf"]
            r = {"wf": dict(zip(ERAS, map(float, Net(t, t.gross.to_numpy()).pts(q).round(2)))), "late_measured_cost": measured(t, q, M)}
            for p, rd in (("y22", mx._y22), ("f15", mx._f15)):
                x, z = P[p]
                r[p] = rd(x.assign(net=Net(x, x.gross.to_numpy())(z)))
            if a is None:
                doc["base"][f"s{s}"] = r
                continue
            r["trades_cut"] = {e: round(float((q[t.era == e] < 1).mean()), 3) for e in ERAS}
            r["stake_kept"] = {e: round(float((t.stake * q)[t.era == e].sum() / t.stake[t.era == e].sum()), 3) for e in ERAS}
            r["gain_equal_stake"] = {e: round(r["wf"][e] / r["stake_kept"][e] - doc["base"][f"s{s}"]["wf"][e], 2) if r["stake_kept"][e] else None for e in ERAS}
            r["stake_kept_by_fold"] = {f: round(float((t.stake * q)[ix].sum() / t.stake[ix].sum()), 2) for f, ix in sorted(t.groupby("fold").groups.items())}
            doc["arms"][a].setdefault("books", {})[f"s{s}"] = r
    for a in ARMS:
        x, b = doc["arms"][a], doc["base"]
        x["rules"]["4_2022_risk"] = all(x["books"][f"s{s}"]["y22"]["risk_met"] for s in SEEDS)
        x["rules"]["5_measured_cost"] = all(x["books"][f"s{s}"]["late_measured_cost"] > b[f"s{s}"]["late_measured_cost"] for s in SEEDS)
        x["GO"] = all(x["rules"].values())
    doc["verdict"] = "GO" if any(doc["arms"][a]["GO"] for a in ARMS) else "NO_GO"
    (OUT / "result.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps(doc, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit({"check": check, "run": run}[sys.argv[1]]())
