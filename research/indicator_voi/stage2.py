"""045 T012: stage 2 -- can each column's 24-bar bit be forecast, and beyond persistence?

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.indicator_voi.stage2 [--phase persistence|challengers|all]

Persistence P (logistic on [c[t], c[t] - c[t-24]]) for every eligible column; challengers I (HGB on P's
features + the indicator-tagged columns, no ni:*) and N (HGB on P's features + ni:*) for stage 1's
selection. Walk-forward per 044 window: training rows are tradeable gbb candidates with t + 24 bars <
test_start, seeded subsample <= 80k; test rows are the window's trades. Columns whose values are identical
on every row used are computed once (pure caching). Parts are checkpointed under results/stage2_parts/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from research.indicator_screen import harvest as H
from research.indicator_screen import panel as P
from research.indicator_voi import common as C
from research.indicator_voi import stats as S
from research.indicator_voi.extract import tags

OUT = C.RESULTS / "stage2.json"
PARTS = C.RESULTS / "stage2_parts"
FORECASTS = C.RESULTS / "forecasts.feather"
BAR = pd.Timedelta(minutes=15)
CHUNK = 60


# ---------------------------------------------------------------- rows
class Rows:
    """Panel rows used anywhere: tradeable gbb candidates (training pool) and the trades' signal bars (test),
    with each row's position 24 bars back / ahead on the same pair (-1 if not exactly 24 bars away)."""

    def __init__(self, trades: pd.DataFrame):
        self.pairs = P.screen_pairs()
        pidx = {p: i for i, p in enumerate(self.pairs)}
        self.seg, rows_pair, rows_pos, self.cand = [], [], [], []
        self.trade_row = np.full(len(trades), -1)
        start = 0
        for i, pair in enumerate(self.pairs):
            f = H.read_cache(pair, ["meta:data_ok", "volume", "base:gbb_candidate"], C.CACHE)
            d = pd.DatetimeIndex(f["date"])
            ok = f["meta:data_ok"].to_numpy() > 0
            cand = np.where(ok & (f["volume"].to_numpy() > 0) & (f["base:gbb_candidate"].to_numpy() > 0))[0]
            g = trades[trades["pair"] == pair]
            tp = d.get_indexer(pd.DatetimeIndex(g["t"]))
            keep = np.union1d(cand, tp[tp >= 0])
            rows_pair.append(np.full(len(keep), i, np.int16))
            rows_pos.append(keep)
            self.cand.append(np.isin(keep, cand))
            loc = {p: start + j for j, p in enumerate(keep)}
            for tid, p in zip(g.index.to_numpy(), tp):
                if p >= 0:
                    self.trade_row[tid] = loc[p]
            self.seg.append((pair, d, ok, keep, start))
            start += len(keep)
        self.pair = np.concatenate(rows_pair)
        self.pos = np.concatenate(rows_pos)
        self.cand = np.concatenate(self.cand)
        self.date = np.concatenate([s[1][s[3]].values for s in self.seg])
        self.n = start
        _ = pidx

    def values(self, cols: list[str]) -> dict[str, np.ndarray]:
        """{col: (3, n) float32 array of [c[t-24], c[t], c[t+24]]}; NaN where the shifted row is not exactly 24
        bars away, or (for t+24) not data_ok."""
        out = {c: np.full((3, self.n), np.nan, np.float32) for c in cols}
        for pair, d, ok, keep, start in self.seg:
            f = H.read_cache(pair, cols, C.CACHE)
            sl = slice(start, start + len(keep))
            for k, sh in ((0, -C.HORIZON), (1, 0), (2, C.HORIZON)):
                q = keep + sh
                good = (q >= 0) & (q < len(d))
                gq = np.where(good)[0]
                good[gq] &= (d[q[gq]] - d[keep[gq]]) == sh * BAR
                if sh > 0:
                    good[gq] &= ok[q[gq]]
                for c in cols:
                    if c in f:
                        v = f[c].to_numpy(np.float32)
                        a = np.full(len(keep), np.nan, np.float32)
                        a[good] = v[q[good]]
                        out[c][k, sl] = a
        for c in cols:
            out[c][~np.isfinite(out[c])] = np.nan
        return out


def train_rows(rows: Rows, test_start: pd.Timestamp, window_index: int) -> np.ndarray:
    """Training pool for a window: candidates with t + 24 bars < test_start, seeded uniform subsample."""
    limit = (test_start - C.HORIZON * BAR).to_datetime64()
    pool = np.where(rows.cand & (rows.date < limit))[0]
    if len(pool) > C.MAX_TRAIN:
        rng = np.random.default_rng(C.SEED + window_index)
        pool = np.sort(rng.choice(pool, C.MAX_TRAIN, replace=False))
    return pool


# ---------------------------------------------------------------- models
def pfeat(v: np.ndarray) -> np.ndarray:
    return np.stack([v[1], v[1] - v[0]], axis=1)


def label(v: np.ndarray, thr: float) -> np.ndarray:
    d = v[2] - v[1]
    return np.where(np.isfinite(d), (d > thr).astype(np.float32), np.nan)


def fit_persistence(Xtr, ytr, Xte) -> np.ndarray:
    ok = np.isfinite(Xtr).all(1) & np.isfinite(ytr)
    p = np.full(len(Xte), np.nan)
    if ok.sum() < 100 or len(np.unique(ytr[ok])) < 2:
        return p
    sc = StandardScaler().fit(Xtr[ok])
    m = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(Xtr[ok]), ytr[ok])
    te = np.isfinite(Xte).all(1)
    if te.any():
        p[te] = m.predict_proba(sc.transform(Xte[te]))[:, 1]
    return p


def fit_hgb(Xtr, ytr, Xte) -> np.ndarray:
    ok = np.isfinite(ytr)
    if ok.sum() < 100 or len(np.unique(ytr[ok])) < 2:
        return np.full(len(Xte), np.nan)
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, early_stopping=False,
                                       random_state=C.SEED).fit(Xtr[ok], ytr[ok])
    return m.predict_proba(Xte)[:, 1]


def base_rate(ytr) -> float:
    y = ytr[np.isfinite(ytr)]
    return float(y.mean()) if len(y) else float("nan")


# ---------------------------------------------------------------- driver
def column_hash(v: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(np.nan_to_num(v, nan=-9e30)).tobytes()).hexdigest()


def run(columns: list[str], forecasters: tuple[str, ...], trades: pd.DataFrame, cols_meta: dict, rows: Rows,
        side: dict[str, np.ndarray] | None, tag: str) -> None:
    PARTS.mkdir(parents=True, exist_ok=True)
    wins = C.windows()
    trows = rows.trade_row
    for i in range(0, len(columns), CHUNK):
        part = PARTS / f"{tag}_{i:04d}.feather"
        if part.exists():
            continue
        chunk = columns[i:i + CHUNK]
        t0 = time.time()
        vals = rows.values(chunk)
        seen: dict[str, pd.DataFrame] = {}
        recs = []
        for c in chunk:
            h = column_hash(vals[c]) + f"{cols_meta[c]['threshold']!r}"
            if h in seen:
                recs.append(seen[h].assign(column=c))
                continue
            v, thr = vals[c], cols_meta[c]["threshold"]
            X, y = pfeat(v), label(v, thr)
            out = []
            for wi, (w, (a, b)) in enumerate(wins.items()):
                tids = trades.index[(trades["window"] == w).to_numpy() & (trows >= 0)].to_numpy()
                if not len(tids):
                    continue
                te = trows[tids]
                tr = train_rows(rows, a, wi)
                br = base_rate(y[tr])
                for fc in forecasters:
                    if fc == "P":
                        p = fit_persistence(X[tr], y[tr], X[te])
                    else:
                        Z = np.concatenate([X, side[fc]], axis=1)
                        p = fit_hgb(Z[tr], y[tr], Z[te])
                    out.append(pd.DataFrame({"tid": tids, "forecaster": fc, "p": p.astype(np.float32),
                                             "base_rate": np.float32(br)}))
            df = pd.concat(out, ignore_index=True)
            seen[h] = df
            recs.append(df.assign(column=c))
        pd.concat(recs, ignore_index=True).to_feather(part)
        print(f"{tag} {i + len(chunk)}/{len(columns)} columns ({len(seen)} distinct) {time.time() - t0:.0f}s", flush=True)


def side_features(rows: Rows) -> dict[str, np.ndarray]:
    tg = tags()
    ind = [c for c, t in tg.items() if t == "indicator" and not c.startswith("ni:") and c in set(_value_cols())]
    ni = [c for c in _value_cols() if c.startswith("ni:")]
    out = {}
    for name, cols in (("I", ind), ("N", ni)):
        M = np.full((rows.n, len(cols)), np.nan, np.float32)
        for j in range(0, len(cols), CHUNK):
            v = rows.values(cols[j:j + CHUNK])
            for k, c in enumerate(cols[j:j + CHUNK]):
                M[:, j + k] = v[c][1]
        out[name] = M
        print(f"side features {name}: {len(cols)} columns", flush=True)
    return out


def _value_cols() -> list[str]:
    from research.indicator_voi.extract import value_columns
    return value_columns()


def summarise(trades: pd.DataFrame, deltas: pd.DataFrame, cols_meta: dict, selection: list[str]) -> dict:
    f = pd.concat([pd.read_feather(p) for p in sorted(PARTS.glob("*.feather"))], ignore_index=True)
    f["bit_hat"] = np.where(np.isfinite(f["p"]), (f["p"] > f["base_rate"]).astype(np.int8), -1).astype(np.int8)
    era = trades["era"].to_numpy()
    out = {}
    for (c, fc), g in f.groupby(["column", "forecaster"], sort=True):
        bit = S.bits(deltas[c].to_numpy(np.float64), cols_meta[c]["threshold"])
        tid, bh = g["tid"].to_numpy(), g["bit_hat"].to_numpy()
        ba = {}
        for e in C.ERAS:
            m = (era[tid] == e) & (bit[tid] >= 0) & (bh >= 0)
            ba[e] = round(S.balanced_accuracy(bit[tid][m], bh[m]), 4) if m.sum() > 20 else None
        out.setdefault(c, {})[fc] = {"ba": ba, "n_pred": int((bh >= 0).sum())}
    for c, r in out.items():
        if "P" in r:
            for fc in ("I", "N"):
                if fc in r:
                    r[f"skill_{fc}"] = {e: (round(r[fc]["ba"][e] - r["P"]["ba"][e], 4)
                                            if r[fc]["ba"][e] is not None and r["P"]["ba"][e] is not None else None)
                                        for e in C.ERAS}
    keep = f[f["column"].isin(selection)].reset_index(drop=True)
    keep[["tid", "column", "forecaster", "p", "base_rate", "bit_hat"]].to_feather(FORECASTS)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", default="all", choices=("persistence", "challengers", "all", "summary"))
    a = ap.parse_args(argv)
    s1p = C.RESULTS / "stage1.json"
    rc = C.refuse_unless_registered([s1p])
    if rc:
        return rc
    s1 = json.loads(s1p.read_text())
    trades = pd.read_feather(C.RESULTS / "trades.feather")
    deltas = pd.read_feather(C.RESULTS / "deltas.feather")
    cols_meta = json.loads((C.RESULTS / "columns.json").read_text())
    eligible = sorted(c for c, r in s1["columns"].items() if "excluded" not in r)
    selection = s1["selection_stage2"]
    t0 = time.time()
    if a.phase != "summary":
        rows = Rows(trades)
        print(f"rows: {rows.n} ({rows.cand.sum()} candidates), trades matched {np.mean(rows.trade_row >= 0):.4f}", flush=True)
        if a.phase in ("persistence", "all"):
            run(eligible, ("P",), trades, cols_meta, rows, None, "P")
        if a.phase in ("challengers", "all"):
            side = side_features(rows)
            run(selection, ("I", "N"), trades, cols_meta, rows, side, "IN")
    res = summarise(trades, deltas, cols_meta, selection)
    wall = round(time.time() - t0)
    if a.phase == "summary" and OUT.exists():        # a summary re-run keeps the compute run's wall time
        wall = json.loads(OUT.read_text()).get("wall_seconds", wall)
    C.write_json(OUT, {"n_persistence": sum("P" in r for r in res.values()), "selection": selection,
                       "wall_seconds": wall, "columns": res})
    print(f"stage 2 summary: {len(res)} columns -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
