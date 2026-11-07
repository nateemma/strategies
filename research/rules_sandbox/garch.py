"""GARCH volatility features for the sandbox (nnnc_first_uses.json; brief: research/rules_sandbox/BRIEF.md).

Per pair and training cutoff, parameters come from bars before the cutoff only; the filter then runs forward with those
parameters fixed, so a feature on bar t reads closes up to t's and no parameter from t's fold.

Series: bars with volume > 0 (about a third of bars have none), log close-to-close return, 0 across a gap over 24 h,
divided by a 96-slot time-of-day scale taken from the same training bars.

Models: zero mean, Student-t. GJR-GARCH(1,1) and GARCH(1,1).
Features on the row of bar t (its close is known when the entry is decided):
  shock        x_t / sigma_t, the return against the variance forecast made one bar earlier (GJR)
  vol_ratio    sigma_{t+1} / root mean training variance (GJR), the forecast for the bar the entry fills in
  asym         sigma_{t+1} GJR / sigma_{t+1} GARCH, above 1 when recent falls have raised the forecast
  persistence  alpha + gamma / 2 + beta (GJR), one value per pair and cutoff
Cuts: the pair's own 20% and 80% training quantiles.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.rules_sandbox.garch fit [--workers 4]
    ... garch book-cuts round 2's cuts, from the book's entry rows in each validation tail
    ... garch corr      correlation with atr_pct_roll, bb_width and volreg, read before any screen
"""
from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from research.rules_sandbox import manifest as M

HERE = Path(__file__).resolve().parent
OUT = M.DATA / "garch"
FITS = HERE / "garch_fits.json"
CORR = HERE / "garch_corr.json"
BOOK_CUTS = HERE / "garch_book_cuts.json"
FEATURES = ("shock", "vol_ratio", "asym")
QS = (0.2, 0.8)
GAP = np.timedelta64(24, "h")


def returns(close: np.ndarray, volume: np.ndarray, dates: np.ndarray) -> tuple:
    """(positions of the bars with volume, log return on each); the first is 0, and so is one across a gap over 24 h."""
    keep = np.flatnonzero((volume > 0) & (close > 0))
    r = np.zeros(len(keep))
    if len(keep) > 1:
        r[1:] = np.diff(np.log(close[keep]))
        r[1:][np.diff(dates[keep]) > GAP] = 0.0
    return keep, r


def slots(dates: np.ndarray) -> np.ndarray:
    return ((dates.astype("datetime64[m]").astype(np.int64) % 1440) // 15).astype(int)


def seasonal_scale(r: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """Root mean square return per time-of-day slot. The scale of each slot comes only from the bars passed in."""
    s = np.array([np.sqrt(np.mean(r[slot == i] ** 2)) if (slot == i).any() else np.nan for i in range(96)])
    s[~(s > 0)] = np.sqrt(np.mean(r**2))
    return s


def variance(x: np.ndarray, omega: float, alpha: float, gamma: float, beta: float, h0: float) -> np.ndarray:
    """h[t] = the variance forecast for x[t], from x[:t]; one more entry than x, so h[len(x)] is the next bar's."""
    h = np.empty(len(x) + 1)
    h[0] = h0
    e2 = x * x
    down = gamma * e2 * (x < 0)
    for t in range(len(x)):
        h[t + 1] = omega + alpha * e2[t] + down[t] + beta * h[t]
    return h


def fit_one(x: np.ndarray, o: int) -> dict:
    from arch import arch_model

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = arch_model(x, mean="Zero", vol="GARCH", p=1, o=o, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False)
    p = res.params
    cv = np.asarray(res.conditional_volatility, dtype=float)
    return {"omega": float(p["omega"]), "alpha": float(p["alpha[1]"]), "gamma": float(p["gamma[1]"]) if o else 0.0,
            "beta": float(p["beta[1]"]), "nu": float(p["nu"]), "h0": float(cv[0] ** 2), "converged": int(res.convergence_flag) == 0,
            "last_sigma": float(cv[-1])}


def _series(close, volume, dates, cutoff: np.datetime64) -> tuple:
    keep, r = returns(close, volume, dates)
    d = dates[keep]
    train = d < cutoff
    sl = slots(d)
    return d, r / seasonal_scale(r[train], sl[train])[sl], int(train.sum())


def _frame(d, x, n: int, gjr: dict, sym: dict) -> pd.DataFrame:
    pars = ("omega", "alpha", "gamma", "beta", "h0")
    hg = variance(x, *[gjr[k] for k in pars])
    hs = variance(x, *[sym[k] for k in pars])
    longrun = float(np.mean(hg[:n]))  # not omega / (1 - persistence): 22 of 147 fits have persistence >= 1
    return pd.DataFrame({"date": d, "shock": x / np.sqrt(hg[:-1]), "vol_ratio": np.sqrt(hg[1:] / longrun), "asym": np.sqrt(hg[1:] / hs[1:])})


def features(close, volume, dates, cutoff: np.datetime64) -> tuple:
    d, x, n = _series(close, volume, dates, cutoff)
    gjr, sym = fit_one(x[:n], 1), fit_one(x[:n], 0)
    df = _frame(d, x, n, gjr, sym)
    # the instrument: this filter must be the fitted model's own on the training bars
    gap = abs(df["shock"].iloc[n - 1] / x[n - 1] * gjr["last_sigma"] - 1.0) if x[n - 1] else 0.0
    if not gap < 1e-6:
        raise ValueError(f"filter differs from the fit's conditional volatility: {gap:.2e}")
    pers = gjr["alpha"] + gjr["gamma"] / 2.0 + gjr["beta"]
    tr = df.iloc[:n]
    cuts = {c: {str(q): float(tr[c].quantile(q)) for q in QS} for c in FEATURES}
    return df, {"gjr": {k: v for k, v in gjr.items() if k != "last_sigma"}, "garch": {k: v for k, v in sym.items() if k != "last_sigma"},
                "persistence": pers, "cuts": cuts, "train_bars": n}


def _job(a: tuple) -> tuple:
    from research.rules_sandbox import cache as C

    pair, cutoff, end = a
    b, vol, dates = C.load_bars(pair)
    if not ((vol > 0) & (dates < np.datetime64(cutoff))).any():
        return pair, cutoff, None, None
    df, info = features(b.close, vol, dates, np.datetime64(cutoff))
    df = df[(df["date"] >= np.datetime64(cutoff)) & (df["date"] <= np.datetime64(end))]
    return pair, cutoff, df.assign(pair=pair), info


def cutoffs() -> dict:
    """train cutoff (YYYYMMDD) -> its fold ids, from the walk-forward plan."""
    plan = json.loads((M.STRAT / "evaluation" / "folds" / "plan_wf_aro_g24.json").read_text())
    out: dict = {}
    for f in plan["folds"]:
        out.setdefault(f["train_timerange"].split("-")[1], []).append(f["fold_id"])
    return out


def fit(workers: int) -> int:
    from research.rules_sandbox import cache as C

    OUT.mkdir(parents=True, exist_ok=True)
    fits = json.loads(FITS.read_text()) if FITS.is_file() else {}
    end = C.LAST_TEST_END.tz_localize(None).to_datetime64()
    todo = [(p, f"{c[:4]}-{c[4:6]}-{c[6:]}", str(end)) for c in cutoffs() if not (OUT / f"{c}.parquet").is_file() for p in C.whitelist()]
    left: dict = {}
    for t in todo:
        left[t[1]] = left.get(t[1], 0) + 1
    rows: dict = {}
    with ProcessPoolExecutor(workers) as ex:
        for pair, cutoff, df, info in ex.map(_job, todo):  # in order, so a cutoff's pairs finish together
            key = cutoff.replace("-", "")
            left[cutoff] -= 1
            if df is None:
                print(pair, cutoff, "no training bars", flush=True)
            else:
                rows.setdefault(key, []).append(df)
                fits.setdefault(key, {})[pair] = info
                print(pair, key, f"persistence {info['persistence']:.4f} gamma {info['gjr']['gamma']:.4f} ok {info['gjr']['converged']}", flush=True)
            if not left[cutoff]:
                pd.concat(rows[key], ignore_index=True).to_parquet(OUT / f"{key}.parquet")
                FITS.write_text(json.dumps(fits, indent=1, sort_keys=True) + "\n")
    return 0


def book_cuts(book_name: str = "cs_aro") -> int:
    """Round 2: 20% and 80% of each feature over the book's own entry rows in the fold's validation tail, pooled across
    pairs. Tails end before the test window. The width book's entries are model-free, so seed 1's tail serves both seeds."""
    from research.rules_sandbox import books as B
    from research.rules_sandbox import cache as C

    book, all_fits, out = B.load(book_name), fits(), {}
    for fold, cfg in book["folds"].items():
        cutoff = cfg["train_timerange"].split("-")[1]
        t = C.load_table("ARO", fold, 1, "tail").sort_values(["pair", "date"]).reset_index(drop=True)
        ent = t[B.base_mask(book, fold, t)]
        rows = []
        for pair, sub in ent.groupby("pair"):
            if pair not in all_fits[cutoff]:
                continue
            b, vol, dates = C.load_bars(pair)
            d, x, n = _series(b.close, vol, dates, np.datetime64(f"{cutoff[:4]}-{cutoff[4:6]}-{cutoff[6:]}"))
            f = _frame(d, x, n, all_fits[cutoff][pair]["gjr"], all_fits[cutoff][pair]["garch"])
            f["date"] = pd.to_datetime(f["date"], utc=True)
            rows.append(sub[["date"]].merge(f, on="date", how="inner"))
        m = pd.concat(rows, ignore_index=True)
        out[cutoff] = {"fold": fold, "entry_rows": len(m), **{c: {str(q): float(m[c].quantile(q)) for q in QS} for c in FEATURES}}
        print(fold, json.dumps(out[cutoff]), flush=True)
    BOOK_CUTS.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


def load(cutoff: str) -> pd.DataFrame:
    f = OUT / f"{cutoff}.parquet"
    if not f.is_file():
        raise FileNotFoundError(f"no GARCH features at {f}; run research.rules_sandbox.garch fit")
    df = pd.read_parquet(f)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df


def fits() -> dict:
    return json.loads(FITS.read_text())


def tail_cut(cutoff: str, feature: str, level: str) -> float:
    return float(json.loads(BOOK_CUTS.read_text())[cutoff][feature][level])


def corr() -> int:
    """Spearman with the existing vol measures, per fold over all rows and over cs_aro's entry rows: median across folds."""
    from research.rules_sandbox import books as B
    from research.rules_sandbox import cache as C

    book = B.load("cs_aro")
    regime = C.load_volreg()
    rows = {}
    for fold, cfg in book["folds"].items():
        t = C.load_table("ARO", fold, 1).sort_values(["pair", "date"]).reset_index(drop=True)
        t["entry"] = B.base_mask(book, fold, t)
        g = load(cfg["train_timerange"].split("-")[1])
        m = t.merge(g, on=["pair", "date"], how="left")
        m["abs_shock"] = m["shock"].abs()
        m["volreg"] = regime.reindex(pd.DatetimeIndex(m["date"]), method="ffill").to_numpy(float)
        for scope, sub in (("all", m[m["volume"] > 0]), ("entries", m[m["entry"]])):
            for fe in ("shock", "abs_shock", "vol_ratio", "asym"):
                for other in ("atr_pct_roll", "bb_width", "volreg"):
                    # pooled across pairs after each pair's own rank, so a pair's price level cannot make the correlation
                    a = sub.groupby("pair")[fe].rank(pct=True)
                    b = sub.groupby("pair")[other].rank(pct=True)
                    rows.setdefault((scope, fe, other), []).append(float(a.corr(b)))
    out = {f"{s}|{f}|{o}": {"median": float(np.nanmedian(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v))} for (s, f, o), v in rows.items()}
    CORR.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "corr", "book-cuts"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    raise SystemExit({"fit": lambda: fit(a.workers), "corr": corr, "book-cuts": book_cuts}[a.cmd]())
