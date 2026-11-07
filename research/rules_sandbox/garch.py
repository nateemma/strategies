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
    ... garch forecast  the forecast test against atr_pct_roll and a rolling measure, and the sizer and exit inputs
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
FC = M.DATA / "garch_forecast"
FORECAST = HERE / "garch_forecast.json"
SIZER_REFS = HERE / "garch_sizer_refs.json"
SIZER_CLIP = (0.5, 1.5)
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


HORIZONS = (4, 24, 96)  # 1 h, 6 h, 24 h of bars with volume


def forecast_frame(close, volume, dates, atr, cutoff: np.datetime64, info: dict, end: np.datetime64) -> pd.DataFrame:
    """Forecasts made at each bar's close of the summed squared return over the next H bars with volume, and what happened.

    GARCH: sum over k of the seasonal variance times E[h(t+k)], from the fold's fixed parameters. ATR: atr_pct_roll squared.
    Rolling: the mean squared return of the last 96 bars. Each is scaled per pair and horizon so its mean equals the realised
    mean on training rows, so the test compares how forecasts move, not their units. `atr_eq` is the one-bar GARCH forecast at
    atr_pct_roll's training level; `sig_24` the root of the calibrated 24 h forecast."""
    keep, r = returns(close, volume, dates)
    d = dates[keep]
    train = d < cutoff
    sl = slots(d)
    scale = seasonal_scale(r[train], sl[train])
    x = r / scale[sl]
    n = int(train.sum())
    g = info["gjr"]
    h = variance(x, g["omega"], g["alpha"], g["gamma"], g["beta"], g["h0"])[1:]
    p, s2 = info["persistence"], scale**2
    c = np.r_[0.0, np.cumsum(r * r)]
    a = atr[keep]
    roll = np.full(len(r), np.nan)
    roll[96:] = (c[97:len(r) + 1] - c[1:len(r) - 95]) / 96.0
    df = pd.DataFrame({"date": d})
    for H in HORIZONS:
        idx = (np.arange(96)[:, None] + np.arange(1, H + 1)) % 96
        k = np.arange(H)
        A, B, C = s2[idx].sum(1), (s2[idx] * p**k).sum(1), (s2[idx] * k).sum(1)
        if p < 1.0 - 1e-6:
            lr = g["omega"] / (1.0 - p)
            f = lr * A[sl] + (h - lr) * B[sl]
        else:
            f = h * A[sl] + g["omega"] * C[sl]
        y = np.full(len(r), np.nan)
        y[:-H] = c[H + 1:] - c[1:-H]
        y[np.r_[d[H:] > end, np.ones(H, dtype=bool)]] = np.nan
        fit_rows = np.zeros(len(r), dtype=bool)
        fit_rows[:max(n - H, 0)] = True  # the target ends before the cutoff
        for name, raw in (("garch", f), ("atr", a * a), ("rolling", roll)):
            ok = fit_rows & np.isfinite(raw) & (raw > 0)
            df[f"{name}_{H}"] = raw * (y[ok].mean() / raw[ok].mean())
        df[f"y_{H}"] = y
    one = np.sqrt(np.maximum(h * s2[(sl + 1) % 96], 1e-18))
    df["atr_eq"] = one * (a[train].mean() / one[train].mean())
    df["sig_24"] = np.sqrt(df["garch_96"].to_numpy(float))
    return df


def _pair_forecast(pair: str, cutoff: str, info: dict) -> pd.DataFrame:
    from research.rules_sandbox import cache as C

    b, vol, dates = C.load_bars(pair)
    day = np.datetime64(f"{cutoff[:4]}-{cutoff[4:6]}-{cutoff[6:]}")
    df = forecast_frame(b.close, vol, dates, b.atr, day, info, C.LAST_TEST_END.tz_localize(None).to_datetime64())
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.assign(pair=pair)


def _forecast_job(a: tuple) -> dict:
    """One pair's fold: losses on test rows, the rows the sizer and exit rules read, and the book's tail entry refs' inputs."""
    pair, fold, cutoff, start, stop, info = a
    df = _pair_forecast(pair, cutoff, info)
    a0, z0 = pd.Timestamp(start, tz="UTC"), pd.Timestamp(stop, tz="UTC")
    return {"pair": pair, "fold": fold, "test": df[(df["date"] >= a0) & (df["date"] <= z0)], "all": df[df["date"] < a0][["date", "sig_24"]].assign(pair=pair)}


def _losses(sub: pd.DataFrame) -> dict:
    """Per horizon and model: QLIKE (mean of log f + y / f) and rank correlation with what happened."""
    out = {}
    for H in HORIZONS:
        ok = sub[f"y_{H}"].notna()
        for m in ("garch", "atr", "rolling"):
            ok &= sub[f"{m}_{H}"].notna() & (sub[f"{m}_{H}"] > 0)
        y = sub.loc[ok, f"y_{H}"].to_numpy(float)
        for m in ("garch", "atr", "rolling"):
            f = sub.loc[ok, f"{m}_{H}"].to_numpy(float)
            out[f"{m}_{H}"] = {"qlike": float(np.mean(np.log(f) + y / f)), "rank": float(pd.Series(f).corr(pd.Series(y), method="spearman")), "n": int(ok.sum())}
    return out


def forecast(workers: int, book_name: str = "cs_aro") -> int:
    """The forecast test (all bars, and the book's entry rows), the feature files, and the sizer's tail references."""
    from research.rules_sandbox import books as B
    from research.rules_sandbox import cache as C

    FC.mkdir(parents=True, exist_ok=True)
    book, all_fits = B.load(book_name), fits()
    jobs = []
    for fold, cfg in book["folds"].items():
        cut = cfg["train_timerange"].split("-")[1]
        jobs += [(p, fold, cut, cfg["test_start"], cfg["test_end"], all_fits[cut][p]) for p in all_fits[cut]]
    perfold: dict = {}
    with ProcessPoolExecutor(workers) as ex:
        for j in ex.map(_forecast_job, jobs):
            perfold.setdefault(j["fold"], []).append(j)
    res, refs = {}, {}
    for fold, cfg in book["folds"].items():
        cut = cfg["train_timerange"].split("-")[1]
        tests = pd.concat([j["test"] for j in perfold[fold]], ignore_index=True)
        tests[["pair", "date", "atr_eq", "sig_24"]].to_parquet(FC / f"{cut}.parquet")
        t = C.load_table("ARO", fold, 1).sort_values(["pair", "date"]).reset_index(drop=True)
        ent = t.loc[B.base_mask(book, fold, t), ["pair", "date"]]
        res[fold] = {"all": _losses(tests), "entries": _losses(tests.merge(ent, on=["pair", "date"]))}
        tail = C.load_table("ARO", fold, 1, "tail").sort_values(["pair", "date"]).reset_index(drop=True)
        te = tail.loc[B.base_mask(book, fold, tail), ["pair", "date", "atr_pct_roll"]]
        m = te.merge(pd.concat([j["all"] for j in perfold[fold]], ignore_index=True), on=["pair", "date"], how="left")
        refs[cut] = {"fold": fold, "entry_rows": len(m)}
        for src, col in (("garch", "sig_24"), ("atr", "atr_pct_roll")):
            v = m[col].dropna().to_numpy(float)
            mid = float(np.median(v))
            refs[cut][src] = {"median": mid, "norm": float(np.mean(np.clip(mid / v, *SIZER_CLIP)))}
        print(fold, json.dumps({f"garch_{H}": round(res[fold]['all'][f'garch_{H}']['qlike'] - res[fold]['all'][f'atr_{H}']['qlike'], 4) for H in HORIZONS}), flush=True)
    SIZER_REFS.write_text(json.dumps(refs, indent=1, sort_keys=True) + "\n")
    FORECAST.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return 0


def sizer_ref(cutoff: str, source: str) -> dict:
    return json.loads(SIZER_REFS.read_text())[cutoff][source]


def load_forecast(cutoff: str) -> pd.DataFrame:
    return pd.read_parquet(FC / f"{cutoff}.parquet")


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
    ap.add_argument("cmd", choices=["fit", "corr", "book-cuts", "forecast"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    raise SystemExit({"fit": lambda: fit(a.workers), "corr": corr, "book-cuts": book_cuts, "forecast": lambda: forecast(a.workers)}[a.cmd]())
