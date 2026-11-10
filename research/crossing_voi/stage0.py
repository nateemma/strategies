"""047 T016: the mechanical forecaster (present-state geometry -> logistic) for every eligible event row,
walk-forward over the 19 windows; BA per era on trades and on candidate bars. Resumable per series.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.crossing_voi.stage0
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from research.crossing_voi import common as C
from research.crossing_voi import grammar as G
from research.indicator_voi import stats as S

PARTS = C.RESULTS / "mech_parts"
BAR = pd.Timedelta(minutes=C.BAR_MIN)


def load_rows():
    from research.indicator_voi.stage2 import Rows

    tr = pd.read_feather(C.TRADES)
    return tr, Rows(tr)


def row_bits(keys: list[str]) -> dict[str, np.ndarray]:
    z = np.load(C.EVENT_ROWS)
    return {k: z[k.replace("|", "__")] for k in keys}


def train_pool(rows, test_start: pd.Timestamp, h: int, wi: int) -> np.ndarray:
    """Candidates whose h-bar outcome ends before the test window (purge = h), seeded subsample."""
    limit = (test_start - h * BAR).to_datetime64()
    pool = np.where(rows.cand & (rows.date < limit))[0]
    if len(pool) > C.MAX_TRAIN:
        rng = np.random.default_rng(C.SEED + wi)
        pool = np.sort(rng.choice(pool, C.MAX_TRAIN, replace=False))
    return pool


def window_eras(tr: pd.DataFrame) -> dict[str, str]:
    return tr.groupby("window")["era"].first().to_dict()


def forecast(keys_by_series: dict[str, list[str]], tr, rows, fitter, side=None, tag="mech", parts=PARTS) -> pd.DataFrame:
    """For each series and its keys: per window fit on the purged pool, predict trade rows + candidate test rows."""
    from research.crossing_voi.features import row_features

    parts.mkdir(parents=True, exist_ok=True)
    wins = C.windows()
    weras = window_eras(tr)
    trow = rows.trade_row
    out = []
    for sid, keys in keys_by_series.items():
        part = parts / f"{tag}_{sid}.feather"
        if part.exists():
            out.append(pd.read_feather(part))
            continue
        t0 = time.time()
        X = row_features(rows, sid)
        if side is not None:
            X = np.concatenate([X, side], axis=1)
        bits = row_bits(keys)
        recs = []
        for wi, (w, (a, b)) in enumerate(wins.items()):
            tids = tr.index[(tr["window"] == w).to_numpy() & (trow >= 0)].to_numpy()
            if not len(tids):
                continue
            te_t = trow[tids]
            te_c = np.where(rows.cand & (rows.date >= a.to_datetime64()) & (rows.date < b.to_datetime64()))[0]
            te = np.concatenate([te_t, te_c])
            for k in keys:
                h = int(k.split("|")[2])
                trn = train_pool(rows, a, h, wi)
                y = bits[k].astype(np.float32)
                y[y < 0] = np.nan
                ytr = y[trn]
                ok = np.isfinite(ytr)
                br = float(ytr[ok].mean()) if ok.any() else np.nan
                p = fitter(X[trn], ytr, X[te])
                n_t = len(te_t)
                recs.append(pd.DataFrame({"key": k, "window": w, "era": weras[w], "kind": "trade", "tid": tids,
                                          "p": p[:n_t].astype(np.float32), "y": y[te_t], "base_rate": np.float32(br)}))
                recs.append(pd.DataFrame({"key": k, "window": w, "era": weras[w], "kind": "cand", "tid": -1,
                                          "p": p[n_t:].astype(np.float32), "y": y[te_c], "base_rate": np.float32(br)}))
        df = pd.concat(recs, ignore_index=True)
        df.to_feather(part)
        out.append(df)
        print(f"{tag} {sid}: {len(keys)} keys, {time.time() - t0:.0f}s", flush=True)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def summarise(f: pd.DataFrame) -> dict:
    f = f.copy()
    f["bit_hat"] = np.where(np.isfinite(f["p"]), (f["p"] > f["base_rate"]).astype(np.int8), -1)
    res = {}
    for (k, kind), g in f.groupby(["key", "kind"], sort=True):
        ba = {}
        for e in C.ERAS:
            m = (g["era"] == e).to_numpy() & np.isfinite(g["y"].to_numpy()) & (g["bit_hat"].to_numpy() >= 0)
            ba[e] = round(S.balanced_accuracy(g["y"].to_numpy()[m], g["bit_hat"].to_numpy()[m]), 4) if m.sum() > 20 else None
        res.setdefault(k, {})[f"ba_{kind}"] = ba
        res[k][f"n_{kind}"] = int(len(g))
    return res


def main() -> int:
    from research.indicator_voi.stage2 import fit_persistence

    rc = C.refuse([C.STAGE1])
    if rc:
        return rc
    s1 = json.loads(C.STAGE1.read_text())
    if not s1.get("instrument_ok"):
        print("REFUSED: stage 1 instrument not OK")
        return 1
    meta = json.loads(C.EVENTS_META.read_text())["rows"]
    keys = sorted(k for k, m in meta.items() if m["eligible"] and m["series"] != G.RANDOM)
    by = {}
    for k in keys:
        by.setdefault(k.split("|")[0], []).append(k)
    t0 = time.time()
    tr, rows = load_rows()
    f = forecast(by, tr, rows, fit_persistence)
    f[f["kind"] == "trade"][["key", "window", "era", "tid", "p", "y", "base_rate"]].reset_index(drop=True).to_feather(C.MECH)
    res = summarise(f)
    wall = round(time.time() - t0)
    if C.STAGE0.exists() and all((PARTS / f"mech_{s}.feather").exists() for s in by):
        wall = max(wall, json.loads(C.STAGE0.read_text()).get("wall_seconds", 0))
    C.write_json(C.STAGE0, {"n_keys": len(res), "wall_seconds": wall, "rows": res})
    print(f"stage 0: {len(res)} keys, {wall}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
