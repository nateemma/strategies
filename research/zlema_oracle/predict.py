"""055 stage 2, predictor half: achievable balanced accuracy A of each target's bit on the book's candidate bars.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.zlema_oracle.predict

Offline, no backtests. Candidates = the book's entry-signal bars inside each fold's test window, from the stage-1
perfect runs' sinks (the candidate set is target-independent; checked). The target is the sinks' r (what the oracle used); a recompute
from OHLCV must agree on >= 99.5% of bits (EMA warm-up differs just after fold starts). Predictors (preregistration.json, stage_2):
  persistence  sign of the target's own past value at t: log(z[t]/z[t-h]) (ZLEMA) or log(c[t]/c[t-h]) (RAW)
  logistic     C=1.0; features = the target's persistence value, ZLEMA-12/24/48 slopes at 1/4/16 bars, RSI14, ADX14,
               ATR%, atr_pct_roll, relative volume, log returns 1/4/16/48. One feature set for every target.
               Anchored walk-forward per fold; training candidates dated < test_start - h bars (f00 has none: unscored)
  null         logistic on day-block-permuted training labels; its BA CI must contain 0.5 in every era
  nnpredict_replay  not available offline (NNPredict's prediction is not in the sinks): reported as such
A = BA per era with a calendar-day (96-bar) block bootstrap 95% CI; for logistic also A - A(persistence), paired on the
same draws. Only the cells that passed stage 1 plus RAW at each h. -> results/achievable.json
"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd
import talib.abstract as ta
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from research.zlema_oracle import zo
from utils.TrendOracleSignals import zlema

SINK = zo.ROOT / "user_data" / "data" / "leak_oracle"
DATA = zo.ROOT / "user_data" / "data" / "binanceus"
OUT = zo.RESULTS / "achievable.json"
BOOT, SEED = 2000, 1
FEATS = (["persist"] + [f"zl{n}_s{k}" for n in zo.SPANS for k in (1, 4, 16)]
         + ["rsi14", "adx14", "atr_pct", "atr_pct_roll", "vol_rel"] + [f"ret_{k}" for k in (1, 4, 16, 48)])


def ba(t: np.ndarray, p: np.ndarray) -> float:
    tp, fn = (t & p).sum(), (t & ~p).sum()
    tn, fp = (~t & ~p).sum(), (~t & p).sum()
    return 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))


def windows(book: str) -> dict:
    plan = json.loads((zo.FOLDS / zo.BOOKS[book][2]).read_text())
    return {f["fold_id"]: (pd.Timestamp(f["test_start"], tz="UTC"), pd.Timestamp(f["test_end"], tz="UTC"))
            for f in plan["folds"]}


def candidates(book: str, tag: str) -> pd.DataFrame:
    base, rows = zo.BOOKS[book][1], []
    for fid, (a, b) in windows(book).items():
        for p in (SINK / f"{base}_{tag}_{fid}").glob("*.feather"):
            d = pd.read_feather(p)
            d["date"] = pd.to_datetime(d["date"], utc=True)
            d = d[(d["date"] >= a) & (d["date"] < b)]
            rows.append(d.assign(pair=p.stem.split("__")[0], fold=fid)[["pair", "date", "fold", "r"]])
    out = pd.concat(rows, ignore_index=True).drop_duplicates(["pair", "date"])
    out["era"] = out["fold"].map(lambda f: "early" if f in zo.EARLY else "late")
    return out.sort_values(["date", "pair"]).reset_index(drop=True)


def pair_frame(pair: str) -> pd.DataFrame:
    d = pd.read_feather(DATA / f"{pair}-15m.feather")
    d["date"] = pd.to_datetime(d["date"], utc=True)
    d = d.sort_values("date").reset_index(drop=True)
    c = d["close"].astype(float)
    lc = np.log(c)
    f = pd.DataFrame({"date": d["date"]})
    for n in zo.SPANS:
        lz = np.log(zlema(c, n))
        f[f"lz{n}"] = lz
        for k in (1, 4, 16):
            f[f"zl{n}_s{k}"] = lz - lz.shift(k)
    f["lc"] = lc
    for k in (1, 4, 16, 48):
        f[f"ret_{k}"] = lc - lc.shift(k)
    f["rsi14"] = ta.RSI(d, timeperiod=14)
    f["adx14"] = ta.ADX(d, timeperiod=14)
    atr = ta.ATR(d, timeperiod=14) / c
    f["atr_pct"], f["atr_pct_roll"] = atr, atr.rolling(20).mean()
    lv = np.log1p(d["volume"].astype(float))
    f["vol_rel"] = lv - lv.rolling(96).mean()
    return f


def frame(book: str, tag: str, pf: dict) -> pd.DataFrame:
    n, h = (int(tag[2:].split("_")[0]), int(tag.split("_h")[1])) if tag.startswith("zl") else (None, int(tag[5:]))
    col = f"lz{n}" if n else "lc"
    d = candidates(book, tag)
    parts = []
    for pair, g in d.groupby("pair"):
        f = pf[pair].copy()
        f["target"] = f[col].shift(-h) - f[col]
        f["persist"] = f[col] - f[col].shift(h)
        parts.append(g.merge(f, on="date", how="left"))
    d = pd.concat(parts, ignore_index=True).sort_values(["date", "pair"]).reset_index(drop=True)
    fin = np.isfinite(d["r"]) & np.isfinite(d["target"])
    # the backtest's ZLEMA warms up from its own startup window, so a few bars after each fold start differ from the
    # full-history value; the sink's r (what the oracle used) is the target. Refuse only if the bits disagree widely.
    flip = float(((d.loc[fin, "r"] > 0) != (d.loc[fin, "target"] > 0)).mean())
    if flip > 0.005:
        raise SystemExit(f"REFUSED: {book} {tag}: recomputed target bit disagrees with the sink on {flip:.2%}")
    d = d[np.isfinite(d["r"])].reset_index(drop=True)
    d["bit"] = (d["r"] > 0).astype(int)
    d.attrs["h"] = h
    d.attrs["bit_disagreement_vs_recomputed"] = round(flip, 5)
    return d


def model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=2000, random_state=SEED))


def day_permute(y: np.ndarray, dates: pd.Series, rng) -> np.ndarray:
    day = dates.dt.floor("D").to_numpy()
    starts = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    blocks = np.split(y, starts[1:])
    return np.concatenate([blocks[k] for k in rng.permutation(len(blocks))])


def walk_forward(d: pd.DataFrame, wins: dict, null: bool = False) -> pd.Series:
    pred = pd.Series(np.nan, index=d.index)
    purge = pd.Timedelta(minutes=15 * d.attrs["h"])
    for i, (fid, (a, _)) in enumerate(wins.items()):
        test = d[d["fold"] == fid]
        train = d[d["date"] < a - purge]
        if not len(test) or train["bit"].nunique() < 2:
            continue
        y = train["bit"].to_numpy()
        if null:
            y = day_permute(y, train["date"], np.random.default_rng(SEED + i))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = model().fit(train[FEATS], y)
        pred.loc[test.index] = (m.predict_proba(test[FEATS])[:, 1] > 0.5).astype(float)
    return pred


def score(d: pd.DataFrame, preds: dict) -> dict:
    out = {}
    for era in ("early", "late"):
        m = (d["era"] == era) & preds["logistic"].notna()
        dd = d[m]
        t = dd["bit"].astype(bool).to_numpy()
        day = dd["date"].dt.floor("D").to_numpy()
        days, inv = np.unique(day, return_inverse=True)
        rng = np.random.default_rng(SEED)
        pick = rng.integers(0, len(days), size=(BOOT, len(days)))
        res, boot = {"n_scored": int(len(dd)), "n_era": int((d["era"] == era).sum()),
                     "folds_scored": sorted(dd["fold"].unique().tolist())}, {}
        for name, p in preds.items():
            pb = p[m].astype(bool).to_numpy()
            agg = np.zeros((len(days), 4))
            np.add.at(agg, inv, np.c_[t & pb, t & ~pb, ~t & ~pb, ~t & pb].astype(float))
            s = agg[pick].sum(axis=1)
            b = 0.5 * (s[:, 0] / (s[:, 0] + s[:, 1]) + s[:, 2] / (s[:, 2] + s[:, 3]))
            boot[name] = b
            res[name] = {"A": round(ba(t, pb), 4), "ci95": [round(float(np.percentile(b, q)), 4) for q in (2.5, 97.5)]}
        for name in ("logistic",):
            diff = boot[name] - boot["persistence"]
            res[name]["minus_persistence"] = round(res[name]["A"] - res["persistence"]["A"], 4)
            res[name]["minus_persistence_ci95"] = [round(float(np.percentile(diff, q)), 4) for q in (2.5, 97.5)]
        res["base_rate"] = round(float(t.mean()), 4)
        res["known_share"] = round(float(((dd["persist"] > 0) == t).mean()), 4)
        out[era] = res
    return out


def edge_diagnostics(pf: dict) -> dict:
    """Descriptive (preregistration): revision, turning-point lag vs a centred 25-bar MA, 1-bar noise."""
    out, lags, noise, rev = {}, {"zlema24": [], "ema24": []}, {"zlema24": [], "ema24": []}, 0
    for pair in sorted(pf):
        c = np.exp(pf[pair]["lc"])
        full = zlema(c, 24)
        cut = zlema(c.iloc[: len(c) - 96], 24)
        rev += int((~np.isclose(full.iloc[: len(cut)].to_numpy(), cut.to_numpy(), rtol=0, atol=0, equal_nan=True)).sum())
        ema = c.ewm(span=24, adjust=False).mean()
        ref = c.rolling(25, center=True).mean()

        def turns(s):
            dd = np.sign(s.diff())
            return np.flatnonzero((dd != dd.shift()).to_numpy() & dd.notna().to_numpy() & dd.shift().notna().to_numpy())
        rt = turns(ref)
        for k, s in (("zlema24", full), ("ema24", ema)):
            st = turns(s)
            j = np.searchsorted(st, rt)
            ok = j < len(st)
            lags[k].append(np.median(st[j[ok]] - rt[ok]))
            noise[k].append(float(np.log(s).diff().std()))
    out["revisions_zlema24_last96"] = rev
    out["turning_point_lag_median_bars"] = {k: round(float(np.median(v)), 2) for k, v in lags.items()}
    out["one_bar_change_std"] = {k: round(float(np.mean(v)), 6) for k, v in noise.items()}
    return out


def main() -> int:
    zo._registered()
    gate = json.loads((zo.RESULTS / "gate.json").read_text())
    pairs = sorted({p.stem.split("__")[0] for p in SINK.glob(f"{zo.BOOKS['nnp'][1]}_raw_h16_f*/*.feather")}
                   | {p.stem.split("__")[0] for p in SINK.glob(f"{zo.BOOKS['wfree'][1]}_raw_h16_f*/*.feather")})
    pf = {p: pair_frame(p) for p in pairs}
    doc = {"edge_diagnostics": edge_diagnostics(pf), "features": FEATS,
           "nnpredict_replay": "not available offline: NNPredict's own prediction is not recorded in the sinks"}
    null_failed = []
    for book in zo.BOOKS:
        tags = gate[book]["zlema_passing"] + [f"raw_h{h}" for h in zo.HS]
        wins, res = windows(book), {}
        n0 = None
        for tag in tags:
            d = frame(book, tag, pf)
            n = len(candidates(book, tag))
            if n0 is not None and n != n0:
                raise SystemExit(f"REFUSED: {book} candidate set differs across cells ({tag}: {n} vs {n0})")
            n0 = n
            preds = {"persistence": (d["persist"] > 0).astype(float).where(d["persist"].notna()),
                     "logistic": walk_forward(d, wins), "null": walk_forward(d, wins, null=True)}
            preds["persistence"] = preds["persistence"].fillna(0.0)
            res[tag] = score(d, preds)
            res[tag]["bit_disagreement_vs_recomputed"] = d.attrs["bit_disagreement_vs_recomputed"]
            for e in ("early", "late"):
                lo, hi = res[tag][e]["null"]["ci95"]
                if not lo <= 0.5 <= hi:
                    null_failed.append(f"{book}:{tag}:{e}")
            print(book, tag, {e: (res[tag][e]["persistence"]["A"], res[tag][e]["logistic"]["A"],
                                  res[tag][e]["logistic"]["minus_persistence_ci95"], res[tag][e]["null"]["A"])
                              for e in ("early", "late")}, flush=True)
        doc[book] = {"n_candidates": n0, "cells": res}
    doc["null_failed"] = null_failed
    zo.RESULTS.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["edge_diagnostics"]), "null_failed", null_failed)
    return 3 if null_failed else 0


if __name__ == "__main__":
    sys.exit(main())
