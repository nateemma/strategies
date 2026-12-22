"""095 anomaly score as a stake-up signal (research/anomaly_sizer/preregistration.json). Re-sizing screen, CPU.
    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.anomaly_sizer.sizer check     # no P&L read
    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.anomaly_sizer.sizer verdict
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]
from research.anomaly_screen import screen as A  # noqa: E402
from research.exit_bound import xb  # noqa: E402
from research.exit_dec.dec import _starts, pts  # noqa: E402

OUT = HERE / "out"
CACHE = Path("/tmp/anomaly_sizer")
ALL = A.SCORES + ("V",)
NPL, MINPOOL, CMAX, WALLET = 200, 50, 3.0, 10000.0


def _plan_starts() -> dict:
    ev = STRAT / "evaluation" / "folds"
    y = {"y" + f["fold_id"]: pd.to_datetime(f["test_start"], utc=True)
         for f in json.loads((ev / "plan_y22m_he2s25mx_1.json").read_text())["folds"]}
    return y | _starts()


def _bars(sym: str) -> pd.DataFrame:
    """094's bars, continued with the f15 backtest's bars after they end (amendment 1)"""
    b = _bars0(sym)
    d = pd.read_feather(A.PRICES.parent / "kraken_f15" / f"{sym}_USDT-15m.feather")
    d = d.set_index(pd.to_datetime(d["date"], utc=True)).sort_index()
    return pd.concat([b, d[d.index > b.index[-1]]])


_bars0, A._bars = A._bars, _bars


def table() -> pd.DataFrame:
    """every trade (both seeds, 2022 / walk-forward / f15) with its percentiles in p_<score> and its liquidity cap"""
    bars, summ, rets, allref = A.load()
    st = _plan_starts()
    qv = {s: (b["volume"] * b["close"]) for s, b in bars.items()}
    ts = []
    for s in (1, 2):
        for p in ("y22", "wf", "f15"):
            t = xb._net(xb.MX0["BOOK"][p].format(s=s)).assign(seed=s, period=p)
            t["fold"] = ("y" if p == "y22" else "") + t.fold_id
            ts.append(t)
    d = A.trade_rows(pd.concat(ts, ignore_index=True), summ)
    d["scored"] = d[A.FEATS].notna().all(axis=1)
    if not (d.bar == d.sig)[d.scored].all():
        raise SystemExit("a scored trade's bar is not its signal bar")
    d["cap"] = [float(qv[s].get(b, np.nan)) / 10 for s, b in zip(d.sym, d.sig)]
    d["start"] = d.fold.map(st)
    for k in ALL:
        d["p_" + k] = np.nan
    for f in sorted(d.fold.unique(), key=lambda x: st[x]):
        sc = A.Scorer(allref[allref.index < st[f] - A.EMBARGO], rets)
        use = d[d.scored & ((d.fold == f) | (d.open_date < st[f]))]
        x = use.set_index("bar")
        S = sc.score(x.assign(pair=use.sym.to_numpy()), rets)
        S.index = use.index
        S["V"] = use.V
        for s in (1, 2):
            pool = use.index[(use.seed == s) & (use.open_date < st[f]) & (use.fold != f)]
            now = use.index[(use.seed == s) & (use.fold == f)]
            if len(pool) < MINPOOL:
                continue
            for k in ALL:
                a = np.sort(S.loc[pool, k].to_numpy())
                v = S.loc[now, k].to_numpy()
                d.loc[now, "p_" + k] = (np.searchsorted(a, v, "left") + np.searchsorted(a, v, "right")) / 2 / len(a)
        print("scored", f, len(use), flush=True)
    return d.sort_values(["seed", "period", "open_date", "pair"]).reset_index(drop=True)


def ratio(p: np.ndarray, stake: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """stake' / stake in one fold: multiplier 0.5 + p, liquidity cap, same total stake"""
    m = np.where(np.isnan(p), 1.0, 0.5 + p)
    lim = np.maximum(cap, stake)
    f = lambda c: np.minimum(c * m * stake, lim)
    lo, hi = 0.0, CMAX
    for _ in range(50):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if f(c).sum() < stake.sum() else (lo, c)
    return f(hi) / stake


def resize(d: pd.DataFrame, p: np.ndarray) -> np.ndarray:
    out = np.ones(len(d))
    stake, cap = d.stake_amount.to_numpy(), d.cap.fillna(0).to_numpy()
    for ix in d.groupby("fold").indices.values():
        out[ix] = ratio(p[ix], stake[ix], cap[ix])
    return out


def get() -> pd.DataFrame:
    CACHE.mkdir(exist_ok=True)
    f = CACHE / "table.pkl"
    if not f.exists():
        table().to_pickle(f)
    return pd.read_pickle(f)


def _parts(d):
    return {(s, p): g.reset_index(drop=True) for (s, p), g in d.groupby(["seed", "period"])}


def check() -> int:
    OUT.mkdir(exist_ok=True)
    d = get()
    one = d[(d.seed == 1) & (d.period == "wf")]
    tr = A.truncation_test({s: A._bars(s) for s in A.TRADED}, one)
    ok_cap = float((d.stake_amount <= d.cap * 1.005).mean())
    r = {"truncation": tr, "stake_within_cap": round(ok_cap, 4), "unscored": int((~d.scored).sum()), "at_cap": round(float((d.stake_amount >= d.cap * 0.98).mean()), 4),
         "trades": {f"{p}_s{s}": len(g) for (s, p), g in _parts(d).items()}, "tilt": {}}
    ok = tr["pass"] and ok_cap >= 0.98
    for k in ALL:
        dev, rho = 0.0, 1.0
        for (s, p), g in _parts(d).items():
            q = resize(g, g["p_" + k].to_numpy())
            a = (g.stake_amount * q).groupby(g.fold).sum() / g.stake_amount.groupby(g.fold).sum()
            dev = max(dev, float((a - 1).abs().max()))
            if p == "wf":
                rho = min(rho, float(pd.Series(q).corr(g["p_" + k], method="spearman")))
        r["tilt"][k] = {"max_total_stake_dev": round(dev, 5), "min_rank_corr": round(rho, 3)}
        ok &= dev <= 0.001 and rho >= 0.8
    r["pass"] = bool(ok)
    (OUT / "instrument.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0 if ok else 1


def _gain(g, q):
    dn = g.net.to_numpy() * (q - 1)
    return {e: pts(float(dn[(g.era == e).to_numpy()].sum()), e) for e in ("early", "late")}


def _risk(g, q) -> dict:
    x = pd.Series(g.net.to_numpy() * q, index=g.close_date).sort_index().cumsum() + WALLET
    dd = 1 - x / np.maximum(x.cummax(), WALLET)
    return {"total_pct": round(100 * (x.iloc[-1] / WALLET - 1), 2), "max_dd": round(100 * float(dd.max()), 2)}


def _peak(g, q) -> float:
    s = g.stake_amount.to_numpy() * q
    e = pd.DataFrame({"t": pd.concat([g.close_date, g.open_date]), "o": [0] * len(g) + [1] * len(g), "d": np.r_[-s, s]})
    return round(float(e.sort_values(["t", "o"]).d.cumsum().max()), 0)


def verdict() -> int:
    f = OUT / "instrument.json"
    if not f.exists() or not json.loads(f.read_text())["pass"]:
        print("*** instrument not passed -- no P&L read")
        return 1
    P = _parts(get())
    doc = {"unit": "points/yr of the 10k wallet at equal total stake per fold", "base_2022": {}, "scores": {}}
    for s in (1, 2):
        doc["base_2022"][s] = _risk(P[(s, "y22")], np.ones(len(P[(s, "y22")])))
    V = {s: _gain(P[(s, "wf")], resize(P[(s, "wf")], P[(s, "wf")].p_V.to_numpy())) for s in (1, 2)}
    for k in ALL:
        R, ok = {}, k != "V"
        for s in (1, 2):
            g = P[(s, "wf")]
            p = g["p_" + k].to_numpy()
            q = resize(g, p)
            gn = _gain(g, q)
            folds = [ix for _, ix in sorted(g.groupby("fold").indices.items())]   # rows are in open-time order
            sh, ii = [], []
            for j in range(NPL):
                rng = np.random.default_rng(j)
                a, b = p.copy(), p.copy()
                for ix in folds:
                    a[ix] = np.roll(p[ix], int(rng.integers(1, len(ix))))
                    b[ix] = rng.permutation(p[ix])
                sh.append(_gain(g, resize(g, a)))
                ii.append(_gain(g, resize(g, b)))
            r = {}
            for e in ("early", "late"):
                r[e] = {"gain": round(gn[e], 2), "V_gain": round(V[s][e], 2),
                        "beats_shift": round(float(np.mean([gn[e] > x[e] for x in sh])), 3),
                        "beats_iid": round(float(np.mean([gn[e] > x[e] for x in ii])), 3),
                        "shift_p10_p50_p90": [round(float(v), 2) for v in np.percentile([x[e] for x in sh], [10, 50, 90])]}
                ok &= r[e]["gain"] >= 1.0 and gn[e] > V[s][e] and r[e]["beats_shift"] >= 0.90
            y, z = P[(s, "y22")], P[(s, "f15")]
            r["y22"] = _risk(y, resize(y, y["p_" + k].to_numpy()))
            ok &= r["y22"]["total_pct"] >= -15 and r["y22"]["max_dd"] <= 25
            qz = resize(z, z["p_" + k].to_numpy())
            r["f15_gain_pct"] = round(100 * float((z.net * (qz - 1)).sum()) / WALLET, 2)
            r["peak_stake"] = [_peak(g, np.ones(len(g))), _peak(g, q)]
            R[f"s{s}"] = r
        R["PASS"] = bool(ok)
        doc["scores"][k] = R
        for s in ("s1", "s2"):
            print(k, s, json.dumps(R[s]))
        print("  ->", "PASS" if ok else ("control" if k == "V" else "no pass"), flush=True)
    doc["PASS"] = [k for k in A.SCORES if doc["scores"][k]["PASS"]]
    (OUT / "verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("base 2022", doc["base_2022"], "PASS:", doc["PASS"])
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "verdict": verdict}[sys.argv[1]]())
