"""063 cross-venue lead-lag screen (preregistration.json): Binance global 15m -> binance.us 15m, 10 book pairs.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.xvenue.screen

CPU-only, no freqtrade. Reads 035's verified global_spot archives with zipfile (nothing extracted or executed),
the backtests' binance.us feathers and the binance.us API trade counts. Writes results/screen.json.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")              # before numpy / sklearn load

import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
DATA = STRAT.parent / "data"
OUT = HERE / "results"
PAIRS = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT")
H = (1, 2, 4, 8)
K = (1, 2, 4, 8)
COST = 30e-4
END = pd.Timestamp("2026-09-07 23:45", tz="UTC")
EARLY = tuple(f"f{i:02d}" for i in range(8))
PURGE = 96
DRAWS = 2000


def load_global(sym: str) -> pd.Series:
    rows = []
    for f in sorted((DATA / "external" / "global_spot" / f"{sym}USDT").glob("*.zip")):
        with zipfile.ZipFile(f) as z:
            raw = z.read(z.namelist()[0]).decode()
        t = pd.read_csv(io.StringIO(raw), header=None, usecols=[0, 4], names=["ot", "close"])
        t = t[pd.to_numeric(t.ot, errors="coerce").notna()]
        ot = t.ot.astype("int64").to_numpy()
        ot = np.where(ot > 10 ** 14, ot // 1000, ot)                      # us timestamps from 2025 -> ms
        rows.append(pd.Series(t.close.astype(float).to_numpy(), index=pd.to_datetime(ot, unit="ms", utc=True)))
    s = pd.concat(rows).sort_index()
    return s[~s.index.duplicated()]


def load_us(sym: str) -> pd.DataFrame:
    f = pd.read_feather(DATA / "binanceus" / f"{sym}_USDT-15m.feather")
    f["date"] = pd.to_datetime(f["date"], utc=True)
    tr = {}
    for line in open(DATA / "external" / "us_spot" / f"{sym}USDT" / "klines.jsonl"):
        for k in json.loads(line):
            tr[int(k[0])] = int(k[8])
    tc = pd.Series(tr)
    tc.index = pd.to_datetime(tc.index, unit="ms", utc=True)
    f = f.set_index("date")
    f["trades"] = tc.reindex(f.index)
    return f[["close", "trades"]]


def pair_frame(sym: str) -> pd.DataFrame:
    u = load_us(sym)
    u = u[u.index <= END]
    g = load_global(sym).reindex(u.index)
    lu, lg = np.log(u.close), np.log(g)
    d = pd.DataFrame({"gap": lg - lu, "trades": u.trades}, index=u.index)
    for k in K:
        d[f"dg_{k}"] = lg.diff(k) - lu.diff(k)
    for h in H:
        d[f"r_{h}"] = lu.shift(-h) - lu
    d["ru_1"] = lu.diff()
    for L_ in range(5):
        d[f"rg_1_lag{L_}"] = lg.diff().shift(L_)             # global return L bars before the us bar (within the pair)
    d["pair"] = f"{sym}/USDT"
    return d


def _boot_mean(x: np.ndarray, day: np.ndarray, rng) -> tuple[float, list, float]:
    """mean of x with a calendar-day bootstrap: (mean, 95% CI, one-sided p of mean <= 0)"""
    ud, inv = np.unique(day, return_inverse=True)
    s, n = np.bincount(inv, x), np.bincount(inv)
    pick = rng.integers(0, len(ud), size=(DRAWS, len(ud)))
    m = s[pick].sum(1) / np.maximum(n[pick].sum(1), 1)
    return float(x.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], \
        float(((m <= 0).sum() + 1) / (DRAWS + 1))


def _boot_ic(x: np.ndarray, y: np.ndarray, day: np.ndarray, rng) -> tuple[float, list]:
    """Spearman IC (pooled ranks) with a calendar-day bootstrap of the rank correlation"""
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    ud, inv = np.unique(day, return_inverse=True)
    S = [np.bincount(inv, v) for v in (rx, ry, rx * ry, rx * rx, ry * ry, np.ones_like(rx))]
    pick = rng.integers(0, len(ud), size=(DRAWS, len(ud)))
    sx, sy, sxy, sxx, syy, n = (v[pick].sum(1) for v in S)
    ic = (sxy - sx * sy / n) / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
    return float(np.corrcoef(rx, ry)[0, 1]), [float(np.percentile(ic, 2.5)), float(np.percentile(ic, 97.5))]


def _holm(p: list[float]) -> list[float]:
    o = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(run, 1.0)
    return adj.tolist()


def main() -> int:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    from research.fld import builtin  # noqa: F401
    from research.fld import design as DZ
    from research.fld import labels as L
    from research.fld import runner as R
    from research.wfilter.scores import plan_folds

    rng = np.random.default_rng(1)
    folds = plan_folds("w_free_b150w")
    frames = {s: pair_frame(s) for s in PAIRS}
    lab = next(x for x in L.grid(R.prereg()["grid"]) if x.name == "dir_mkt_h8_all")
    F = DZ.future()
    cov, test_rows = {}, []
    feats = ["gap", *[f"dg_{k}" for k in K]]
    auc_rows = []
    for f in folds:
        era = "early" if f["fold_id"] in EARLY else "late"
        tr_end = f["test_start"] - pd.Timedelta(minutes=15 * PURGE)
        train = pd.concat([d[(d.index >= f["train_start"]) & (d.index < tr_end)] for d in frames.values()])
        cut = float(np.nanquantile(train.gap, 0.9))
        y_tr, X_tr = [], []
        for s, d in frames.items():
            p = f"{s}/USDT"
            y = pd.Series(lab.for_fold(f["fold_id"], F[p]), index=pd.DatetimeIndex(F[p]["date"]))
            d = d.assign(y=y.reindex(d.index))
            tr = d[(d.index >= f["train_start"]) & (d.index < tr_end)].iloc[::4]
            k = (tr.y >= 0) & tr[feats].notna().all(1)
            y_tr.append((tr.y[k] == 2).astype(int)); X_tr.append(tr.loc[k, feats])
            te = d[(d.index >= f["test_start"]) & (d.index < min(f["test_end"], END + pd.Timedelta(minutes=15)))]
            cov.setdefault(p, {})[f["fold_id"]] = {"bars": int(len(te)), "gap_known": round(float(te.gap.notna().mean()), 4)}
            test_rows.append(te.assign(era=era, fold_id=f["fold_id"], top=te.gap >= cut,
                                       stale_ok=te.trades >= d.trades.median()))
        m = HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=0.05, random_state=1)
        m.fit(pd.concat(X_tr), pd.concat(y_tr))
        for te in test_rows[-len(frames):]:
            k = (te.y >= 0) & te[feats].notna().all(1)
            if not k.any():     # a pair-fold with no labelled test bar (f14 cut at the data end)
                continue
            auc_rows.append(pd.DataFrame({"era": era, "y": (te.y[k] == 2).astype(int).to_numpy(),
                                          "hgb": m.predict_proba(te.loc[k, feats])[:, 1],
                                          "gap": te.gap[k].to_numpy(), "dg_8": te.dg_8[k].to_numpy()}))
    T = pd.concat(test_rows)
    T["day"] = T.index.floor("D")
    A = pd.concat(auc_rows)
    out = {"coverage": cov, "eras": {}}
    for era in ("early", "late"):
        e = T[T.era == era]
        r = {"bars": int(len(e)), "share_abs_gap_gt_30bp": round(float((e.gap.abs() > COST).mean()), 4)}
        ic = {}
        for x in ("gap", "dg_1"):
            for h in H:
                k = e[[x, f"r_{h}"]].notna().all(1)
                v, c = _boot_ic(e.loc[k, x].to_numpy(), e.loc[k, f"r_{h}"].to_numpy(), e.day[k].to_numpy(), rng)
                ic[f"{x}_h{h}"] = {"ic": round(v, 4), "ci": [round(z, 4) for z in c]}
        r["T1_ic"] = ic
        r["T1_present"] = bool(ic["gap_h1"]["ci"][0] > 0)
        t2 = {}
        for sub, sel in (("all", e.top), ("non_stale", e.top & e.stale_ok)):
            g = e[sel]
            res = {}
            for h in H:
                k = g[f"r_{h}"].notna()
                net = g.loc[k, f"r_{h}"].to_numpy() - COST
                mu, c, p = _boot_mean(net, g.day[k].to_numpy(), rng)
                gross = float(g.loc[k, f"r_{h}"].mean())
                res[f"h{h}"] = {"n": int(k.sum()), "gross_bp": round(1e4 * gross, 2), "net_bp": round(1e4 * mu, 2),
                                "ci_bp": [round(1e4 * z, 2) for z in c], "p": round(p, 5)}
            for hk, a in zip(res, _holm([res[x]["p"] for x in res])):
                res[hk]["p_holm"] = round(a, 5)
                res[hk]["pass"] = bool(a < 0.05 and res[hk]["ci_bp"][0] > 0)
            t2[sub] = res
        r["T2_top_decile"] = t2
        terc = pd.qcut(e.trades.rank(method="first"), 3, labels=["low", "mid", "high"])
        r["T2_by_trades_tercile_h1_net_bp"] = {str(q): round(1e4 * float(e[e.top & (terc == q)].r_1.mean() - COST), 2)
                                              for q in ("low", "mid", "high")}
        a = A[A.era == era]
        r["T3_auc_dir_mkt_h8"] = {c: round(float(roc_auc_score(a.y, a[c])), 4) for c in ("dg_8", "gap", "hgb")}
        r["T3_reference_059_raw8_xa_tree"] = {"early": 0.622, "late": 0.638}[era]
        r["per_pair_ic_gap_h1"] = {p: round(float(g[["gap", "r_1"]].dropna().corr("spearman").iloc[0, 1]), 4)
                                   for p, g in e.groupby("pair")}
        r["xcorr_us_on_lagged_global"] = {f"lag{L_}": round(float(np.mean([
            g[["ru_1", f"rg_1_lag{L_}"]].dropna().corr().iloc[0, 1] for _, g in e.groupby("pair")])), 4)
            for L_ in range(5)}
        out["eras"][era] = r
    pt = [out["eras"][x]["T2_top_decile"] for x in ("early", "late")]
    out["T1_present_both"] = all(out["eras"][x]["T1_present"] for x in ("early", "late"))
    out["PROMISING"] = any(all(p["all"][f"h{h}"]["pass"] and p["non_stale"][f"h{h}"]["pass"] for p in pt) for h in H)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "screen.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("T1_present_both", "PROMISING")}))
    for era in ("early", "late"):
        r = out["eras"][era]
        print(era, "IC gap h1", r["T1_ic"]["gap_h1"], "| top-decile net", {h: r["T2_top_decile"]["all"][h]["net_bp"]
              for h in r["T2_top_decile"]["all"]}, "| T3", r["T3_auc_dir_mkt_h8"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
