"""094 anomaly-score value screen (research/anomaly_screen/preregistration.json). Estimate only, CPU.
    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.anomaly_screen.screen
Writes out/truncation.json first (refuses to go on if any score changes), then out/screen.json.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]
from research.exit_bound import xb  # noqa: E402
from research.exit_dec.dec import _starts, pts  # noqa: E402

PRICES = STRAT.parent / "data" / "kraken_priced"
OUT = HERE / "out"
TRADED = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT")
W, EMBARGO, Q, NREF, NMP, NPL = 64, pd.Timedelta(days=10), 0.80, 20000, 5000, 10
SCORES = ("S1_robust_z", "S2_mahalanobis", "S3_knn", "S4_isolation_forest", "S5_matrix_profile")


# ---- windows ----------------------------------------------------------------------------------------------------
def _bars(sym: str) -> pd.DataFrame:
    d = pd.read_feather(PRICES / f"{sym}_USDT-15m.feather")
    return d.set_index(pd.to_datetime(d["date"], utc=True)).sort_index()


def summaries(b: pd.DataFrame) -> pd.DataFrame:
    """15-number summary of the W bars ending at each bar (causal: rolling windows end at the row)"""
    r = np.log(b["close"]).diff()
    g = np.log(b["high"] / b["low"])
    v = np.log(b["volume"].clip(lower=1e-12))
    v = v - v.rolling(W).median()
    out = {}
    for k, x in (("r", r), ("g", g), ("v", v)):
        ro = x.rolling(W)
        out.update({f"{k}_mean": ro.mean(), f"{k}_std": ro.std(), f"{k}_last": x, f"{k}_min": ro.min(), f"{k}_max": ro.max()})
    s = pd.DataFrame(out)
    s["V"] = r.rolling(W).std()
    s["ret"] = r
    return s.dropna()


FEATS = [f"{k}_{m}" for k in "rgv" for m in ("mean", "std", "last", "min", "max")]


def mp_score(ret: pd.Series, t: pd.Timestamp) -> float:
    """z-normalised distance of the last 16 returns to their nearest 16-return subsequence in the previous 30 days"""
    h = ret[(ret.index > t - pd.Timedelta(days=30)) & (ret.index <= t)].to_numpy()
    if len(h) < 16 * 4:
        return np.nan
    z = lambda a: (a - a.mean(axis=-1, keepdims=True)) / (a.std(axis=-1, keepdims=True) + 1e-12)
    q = z(h[-16:])
    sub = np.lib.stride_tricks.sliding_window_view(h[:-16], 16)
    return float(np.sqrt(((z(sub) - q) ** 2).sum(axis=1)).min())


# ---- per-fold scorers ---------------------------------------------------------------------------------------------
class Scorer:
    def __init__(self, ref: pd.DataFrame, rets: dict):
        from sklearn.covariance import LedoitWolf
        from sklearn.ensemble import IsolationForest
        from sklearn.neighbors import NearestNeighbors

        self.med = ref[FEATS].median()
        self.mad = (ref[FEATS] - self.med).abs().median().replace(0, 1e-12)
        x = self._std(ref)
        rng = np.random.default_rng(0)
        sel = rng.choice(len(x), size=min(NREF, len(x)), replace=False)
        self.xs = x[sel]
        lw = LedoitWolf().fit(x)
        self.mu, self.prec = lw.location_, lw.precision_
        self.nn = NearestNeighbors(n_neighbors=11).fit(self.xs)
        self.iso = IsolationForest(n_estimators=200, random_state=0).fit(self.xs)
        # reference score distributions -> fixed 80th-percentile thresholds
        refs = {"S1_robust_z": np.abs(self.xs).max(axis=1), "S2_mahalanobis": self._maha(self.xs),
                "S3_knn": self.nn.kneighbors(self.xs)[0][:, 1:].mean(axis=1), "S4_isolation_forest": -self.iso.score_samples(self.xs)}
        rr = ref.iloc[sel[:NMP]]
        refs["S5_matrix_profile"] = np.array([mp_score(rets[p], t) for p, t in zip(rr["pair"], rr.index)])
        self.thr = {k: float(np.nanquantile(v, Q)) for k, v in refs.items()}

    def _std(self, d):
        return ((d[FEATS] - self.med) / self.mad).to_numpy()

    def _maha(self, x):
        dx = x - self.mu
        return np.sqrt(np.einsum("ij,jk,ik->i", dx, self.prec, dx))

    def score(self, d: pd.DataFrame, rets: dict) -> pd.DataFrame:
        x = self._std(d)
        return pd.DataFrame({"S1_robust_z": np.abs(x).max(axis=1), "S2_mahalanobis": self._maha(x),
                             "S3_knn": self.nn.kneighbors(x, n_neighbors=10)[0].mean(axis=1),
                             "S4_isolation_forest": -self.iso.score_samples(x),
                             "S5_matrix_profile": [mp_score(rets[p], t) for p, t in zip(d["pair"], d.index)]},
                            index=d.index)


# ---- data ----------------------------------------------------------------------------------------------------------
def load():
    bars = {s: _bars(s) for s in TRADED}
    summ = {s: summaries(b) for s, b in bars.items()}
    rets = {s: summ[s]["ret"] for s in TRADED}
    allref = pd.concat([summ[s].assign(pair=s).iloc[::4] for s in TRADED]).sort_index()
    return bars, summ, rets, allref


def trade_rows(t: pd.DataFrame, summ: dict) -> pd.DataFrame:
    t = t.copy()
    t["sym"] = t.pair.str.split("/").str[0]
    t["sig"] = t.open_date.dt.floor("15min") - pd.Timedelta(minutes=15)
    rows = []
    for _, r in t.iterrows():
        s = summ[r.sym]
        i = s.index.searchsorted(r.sig, side="right") - 1
        rows.append(s.iloc[i][FEATS + ["V"]].to_dict() | {"bar": s.index[i]} if i >= 0 else {})
    f = pd.DataFrame(rows, index=t.index)
    out = pd.concat([t, f], axis=1)
    out["late_bar"] = out["bar"] > out["sig"]
    return out


def truncation_test(bars: dict, t: pd.DataFrame, n: int = 60) -> dict:
    """summary at the signal bar from full data == from data cut after the signal bar == with wild prices after it"""
    bad, rng = 0, np.random.default_rng(1)
    for _, r in t.iloc[rng.choice(len(t), size=min(n, len(t)), replace=False)].iterrows():
        sym = r.pair.split("/")[0]
        sig = r.open_date.floor("15min") - pd.Timedelta(minutes=15)
        b = bars[sym]
        a = summaries(b[b.index <= sig + pd.Timedelta(days=2)]).loc[:sig].iloc[-1][FEATS]
        c = summaries(b[b.index <= sig]).iloc[-1][FEATS]
        w = b.copy()
        w.loc[w.index > sig, ["open", "high", "low", "close"]] *= 7.0
        e = summaries(w[w.index <= sig + pd.Timedelta(days=2)]).loc[:sig].iloc[-1][FEATS]
        bad += int(not (np.allclose(a, c, equal_nan=True) and np.allclose(a, e, equal_nan=True)))
    return {"checked": int(min(n, len(t))), "changed": bad, "pass": bad == 0}


def _u(k: int, pair: str, t) -> float:
    return int(hashlib.sha256(f"094|{k}|{pair}|{pd.Timestamp(t).isoformat()}".encode()).hexdigest(), 16) / 2 ** 256


# ---- main --------------------------------------------------------------------------------------------------------
def main() -> int:
    OUT.mkdir(exist_ok=True)
    bars, summ, rets, allref = load()
    starts = _starts()
    seeds = {}
    for s in (1, 2):
        t = xb._net(xb.MX0["BOOK"]["wf"].format(s=s))
        if s == 1:
            tr = truncation_test(bars, t)
            (OUT / "truncation.json").write_text(json.dumps(tr, indent=1) + "\n")
            print("truncation", tr)
            if not tr["pass"]:
                print("*** truncation test failed -- no scores joined to trades")
                return 1
        d = trade_rows(t, summ)
        assert not d.late_bar.any()
        parts = []
        for f, g in d.groupby("fold_id"):
            ref = allref[allref.index < starts[f] - EMBARGO]
            sc = Scorer(ref, rets)
            x = g.set_index("bar")
            S = sc.score(x.assign(pair=g.sym.to_numpy()), rets)
            S.index = g.index
            for k in SCORES:
                g[k] = S[k].to_numpy()
                g[k + "_skip"] = g[k] > sc.thr[k]
            parts.append(g)
        d = pd.concat(parts)
        rows = {}
        for k in SCORES:
            r = {}
            for era in ("early", "late"):
                e = d[d.era == era]
                gain = lambda m: pts(-float(e.net[m].sum()), era)
                skip = e[k + "_skip"]
                # volatility and placebo vetoes at the same skip share, fold by fold
                vol_m, pl_m = pd.Series(False, index=e.index), [pd.Series(False, index=e.index) for _ in range(NPL)]
                for f, g in e.groupby("fold_id"):
                    n = int(g[k + "_skip"].sum())
                    if n:
                        vol_m[g.V.nlargest(n).index] = True
                        for j in range(NPL):
                            u = pd.Series([_u(j, p, o) for p, o in zip(g.pair, g.open_date)], index=g.index)
                            pl_m[j][u.nlargest(n).index] = True
                from scipy.stats import spearmanr
                rv = e.V.rank(); rs = e[k].rank(); ry = (e.net / e.stake_amount).rank()
                res = lambda a, b: a - np.polyval(np.polyfit(b, a, 1), b)
                rho = spearmanr(res(rs.to_numpy(), rv.to_numpy()), res(ry.to_numpy(), rv.to_numpy())).correlation
                pg = sorted(gain(m) for m in pl_m)
                r[era] = {"skip_share": round(float(skip.mean()), 4), "gain": round(gain(skip), 2),
                          "vol_gain": round(gain(vol_m), 2), "placebo_gains": [round(x, 2) for x in pg],
                          "beats_placebos": int(sum(gain(skip) > x for x in pg)),
                          "partial_rho": round(float(rho), 4), "rho_with_V": round(float(spearmanr(e[k], e.V).correlation), 3)}
            ok = all(r[h]["gain"] > 0 and r[h]["gain"] > r[h]["vol_gain"] and r[h]["beats_placebos"] >= 6
                     and 0.02 <= r[h]["skip_share"] <= 0.50 for h in ("early", "late"))
            r["PASS"] = bool(ok)
            rows[k] = r
        seeds[s] = rows
    doc = {"basis": "points/yr of the 10k wallet removed by skipping the vetoed trades (removal estimate), Kraken net",
           "seeds": seeds, "PASS_seed1": [k for k in SCORES if seeds[1][k]["PASS"]]}
    (OUT / "screen.json").write_text(json.dumps(doc, indent=1) + "\n")
    for s in seeds:
        for k, r in seeds[s].items():
            print(s, k, {h: {x: r[h][x] for x in ("skip_share", "gain", "vol_gain", "beats_placebos", "partial_rho", "rho_with_V")}
                         for h in ("early", "late")}, "PASS" if r["PASS"] else "")
    print("PASS (seed 1):", doc["PASS_seed1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
