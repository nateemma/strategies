"""043 T028: achievable skill -- causal predictors of the Chikou bit on the census candidates, scored
in the sweep's unit (balanced accuracy on candidate bars), per era.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.leak_oracle.predictors [--workers 2]

logistic (primary): anchored walk-forward per window; training candidates dated before
test_start - 26 candles; median-impute + standardise fitted on training rows only; C=1.0.
ar26 / holt26: 038's corrected forecasters on the trailing 64 candles; bit = forecast 26-candle
log return > 0. null: logistic on day-block-permuted training labels, as pre-registered (the label sequence is cut
into calendar-day blocks, the blocks are shuffled and laid back over the rows in date order, so
within-day structure is kept and alignment with the features is broken); its BA CI must contain 0.5
in every era (exit 3 otherwise). The first implementation rotated the labels circularly instead,
which keeps long trend runs aligned with another stretch's features and biased the null below 0.5.
Also writes logistic's out-of-sample bits for the replay arm.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from research.leak_oracle import census
from research.leak_oracle import common as C
from research.leak_oracle import features as F
from research.leak_oracle.calibrate import balanced_accuracy
from utils import LeakOracle as LO

OUT = C.RESULTS / "achievable.json"
PURGE = pd.Timedelta(minutes=15 * C.HORIZON)
BOOT = 2000
WINDOW = 64


def frame() -> pd.DataFrame:
    d = census.load()
    d = d[np.isfinite(d["r"])].reset_index(drop=True)
    feats = []
    for pair in sorted(d["pair"].unique()):
        f = F.build(pair).reset_index()
        f["pair"] = pair
        feats.append(f)
    return d.merge(pd.concat(feats, ignore_index=True), on=["pair", "date"], how="left")


def model(seed: int = 1):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=2000, random_state=seed))


def day_block_permute(y: np.ndarray, dates: np.ndarray, rng) -> np.ndarray:
    """Labels of date-sorted rows, cut into calendar-day blocks, blocks shuffled and concatenated back."""
    day = pd.DatetimeIndex(dates).floor("D")
    starts = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    blocks = np.split(y, starts[1:])
    return np.concatenate([blocks[k] for k in rng.permutation(len(blocks))])


def walk_forward(d: pd.DataFrame, null: bool = False, seed: int = 1) -> pd.Series:
    cols = list(F.COLUMNS)
    pred = pd.Series(np.nan, index=d.index)
    for i, (w, (a, b)) in enumerate(C.windows().items()):
        test = d[(d["date"] >= a) & (d["date"] < b)]
        train = d[d["date"] < a - PURGE].sort_values("date")
        if not len(test) or train["bit"].nunique() < 2:
            continue
        y = train["bit"].to_numpy()
        if null:
            y = day_block_permute(y, train["date"].to_numpy(), np.random.default_rng(seed + i))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = model(seed).fit(train[cols], y)
            pred.loc[test.index] = (m.predict_proba(test[cols])[:, 1] > 0.5).astype(float)
    return pred


def _trend_task(args):
    model_name, lc = args
    from research.forecast import stat_tier as ST
    try:
        path = ST._path(model_name, lc)
        return float(path[C.HORIZON - 1])
    except Exception:  # counted as a failure, never as a zero forecast (038)
        return np.nan


def trend(d: pd.DataFrame, model_name: str, workers: int) -> tuple[pd.Series, int]:
    tasks, idx = [], []
    for pair, g in d.groupby("pair"):
        px = F.load(pair, "15m").set_index("date")["close"].astype(float)
        lc_all = np.log(px)
        pos = lc_all.index.get_indexer(g["date"])
        for row, p in zip(g.index, pos):
            if p < WINDOW:
                continue
            lc = lc_all.iloc[p - WINDOW:p + 1].to_numpy()
            if np.isfinite(lc).all():
                tasks.append((model_name, lc))
                idx.append(row)
    with Pool(workers) as pool:
        f = pool.map(_trend_task, tasks, chunksize=64)
    out = pd.Series(np.nan, index=d.index)
    out.loc[idx] = f
    failed = int(np.isnan(out.loc[idx]).sum())
    return (out > 0).where(out.notna()).astype(float), failed


def boot_ci(dd: pd.DataFrame, seed: int = 1) -> tuple[float, float]:
    """Day-block bootstrap of BA (96-candle blocks >= N)."""
    day = dd["date"].dt.floor("D")
    t, p = dd["bit"].astype(bool).to_numpy(), dd["pred"].astype(bool).to_numpy()
    agg = pd.DataFrame({"day": day, "tp": t & p, "fn": t & ~p, "tn": ~t & ~p, "fp": ~t & p}).groupby("day").sum()
    m = agg.to_numpy(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(m), size=(BOOT, len(m)))
    s = m[pick].sum(axis=1)
    ba = 0.5 * (s[:, 0] / (s[:, 0] + s[:, 1]) + s[:, 2] / (s[:, 2] + s[:, 3]))
    return float(np.nanpercentile(ba, 2.5)), float(np.nanpercentile(ba, 97.5))


def small_share(dd: pd.DataFrame, wrong: np.ndarray) -> float | None:
    if not wrong.any():
        return None
    small = np.abs(dd["r"].to_numpy()) < np.quantile(np.abs(dd["r"].to_numpy()), 1 / 3)
    return round(float(small[wrong].mean()), 4)


def score(d: pd.DataFrame, pred: pd.Series) -> dict:
    out = {}
    for era in C.ERAS:
        dd = d[(d["era"] == era)].assign(pred=pred).dropna(subset=["pred"])
        n_all = int((d["era"] == era).sum())
        if not len(dd):
            out[era] = {"n_candidates": n_all, "n_scored": 0, "BA": None, "ci95": [None, None]}
            continue
        t, p = dd["bit"].astype(bool).to_numpy(), dd["pred"].astype(bool).to_numpy()
        out[era] = {"n_candidates": n_all, "n_scored": int(len(dd)),
                    "BA": round(balanced_accuracy(t, p), 4), "ci95": [round(x, 4) for x in boot_ci(dd)],
                    "accuracy": round(float((t == p).mean()), 4),
                    "precision": round(float(t[p].mean()), 4) if p.any() else None,
                    "pass_rate": round(float(p.mean()), 4),
                    "small_move_error_share": small_share(dd, t != p)}
    return out


def noise_shares(d: pd.DataFrame) -> dict:
    """Small-|r| error share of each noise model at its calibrated level (pooled census, seed 1)."""
    import json
    calib = json.loads(C.CALIBRATION.read_text())
    w = d[d["window"] != ""].reset_index(drop=True)
    u, z = np.empty(len(w)), np.empty(len(w))
    for pair, ix in w.groupby("pair").indices.items():
        u[ix] = LO.bar_uniform(1, pair, w["date"].iloc[ix])
        z[ix] = LO.bar_normal(1, pair, w["date"].iloc[ix])
    r, s, bit = w["r"].to_numpy(), w["sigma"].to_numpy(), w["bit"].to_numpy(bool)
    out = {}
    for b, k in calib["k"].items():
        ob = LO.oracle_bits(r, s, {"mode": "magnitude", "k": k, "seed": 1}, u, z).astype(bool)
        out[f"magnitude_BA{b}"] = small_share(w, ob != bit)
        p = 1 - float(b)
        ob = LO.oracle_bits(r, s, {"mode": "flip", "p": p, "seed": 1}, u, z).astype(bool)
        out[f"flip_BA{b}"] = small_share(w, ob != bit)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    d = frame()
    preds, fails = {}, {}
    preds["logistic"] = walk_forward(d)
    preds["null"] = walk_forward(d, null=True)
    for m in ("ar", "holt"):
        preds[f"{m}26"], fails[f"{m}26"] = trend(d, m, a.workers)
    res = {p: score(d, s) for p, s in preds.items()}
    null_failed = [e for e in C.ERAS if res["null"][e]["BA"] is not None
                   and not (res["null"][e]["ci95"][0] <= 0.5 <= res["null"][e]["ci95"][1])]
    doc = {"predictors": res, "forecast_failures": fails, "null_failed": null_failed,
           "noise_model_small_move_error_share": noise_shares(d),
           "features": list(F.COLUMNS), "census_sha": census.sha()}
    C.write_json(OUT, doc)
    lg = d.assign(bit=preds["logistic"])[["pair", "date", "bit"]].dropna()
    lg = lg[lg["date"] >= min(a for a, _ in C.windows().values())]
    C.SINK.mkdir(parents=True, exist_ok=True)
    lg.assign(bit=lg["bit"].astype(np.int8)).reset_index(drop=True).to_feather(C.REPLAY_FILE)
    for p, r in res.items():
        print(p, {e: (r[e]["BA"], r[e]["ci95"]) for e in C.ERAS})
    if null_failed:
        print(f"NULL CONTROL FAILED in {null_failed}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
