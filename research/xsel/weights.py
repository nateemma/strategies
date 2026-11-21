"""062: dir_mkt_h8 scores -> per-arm weight tables (preregistration.json), plus the lead-lag diagnostic.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.xsel.weights [--scores]

--scores first runs research/wfilter/scores.py's procedure for dir_mkt_h8_all on raw8_xa (no offline P&L).
Writes results/weights_<arm>.feather (pair, date = signal bar, weight), results/tables.json (sha256) and
results/leadlag.json. Reads the control's recorded ENTRIES only (pair, open_date): no P&L.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")              # before numpy / sklearn load

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
OUT = HERE / "results"
SET, LABEL = "raw8_xa", "dir_mkt_h8_all"
TAG = f"{SET}__{LABEL}"
CONTROL = "w_free_b150w"
PLACEBO_SEEDS = tuple(range(621, 631))


def control_entries() -> pd.DataFrame:
    from research.wfilter.scores import signal_bars

    t = signal_bars(CONTROL)[["fold_id", "pair", "signal"]]
    return t.reset_index(drop=True)


def bar_weights(e: pd.DataFrame, key: np.ndarray) -> np.ndarray:
    """same-bar selector: on bars with >= 2 entries, 2 for key >= the bar's median key, else 1, / bar mean."""
    w = np.ones(len(e))
    for _, idx in e.groupby("signal").indices.items():
        if len(idx) < 2:
            continue
        k = key[idx]
        raw = np.where(k >= np.median(k), 2.0, 1.0)
        w[idx] = raw / raw.mean()
    return w


def size_weights(e: pd.DataFrame, score: np.ndarray, thr: dict, plan_tr: dict) -> np.ndarray:
    th = e.fold_id.map(plan_tr).map(thr).to_numpy(float)
    return np.where(np.isnan(score), 1.0, np.where(score >= th, 2.0 / 1.5, 1.0 / 1.5))


def leadlag(scored_folds: list[dict]) -> dict:
    """own AUC (class 2 vs rest) of -(pair 8-bar past log return - cross-sectional median) on dir_mkt_h8_all."""
    from sklearn.metrics import roc_auc_score

    from research.fld import builtin  # noqa: F401
    from research.fld import design as DZ
    from research.fld import labels as L
    from research.fld import runner as R

    lab = next(x for x in L.grid(R.prereg()["grid"]) if x.name == LABEL)
    F = DZ.future()
    past = pd.concat({p: np.log(R.ohlcv(p).set_index("date")["close"].astype(float)).diff(8)
                      for p in F}, axis=1)
    feat = -(past.sub(past.median(axis=1), axis=0))
    out = {}
    for era in ("early", "late"):
        ys, xs = [], []
        for f in (x for x in scored_folds if x["era"] == era):
            for p in F:
                d = pd.DatetimeIndex(F[p]["date"])
                idx = np.flatnonzero((d >= f["test_start"]) & (d < f["test_end"]))
                y = lab.for_fold(f["fold_id"], F[p])[idx]
                x = feat[p].reindex(d[idx]).to_numpy(float)
                k = (y >= 0) & np.isfinite(x)
                ys.append((y[k] == 2).astype(int)); xs.append(x[k])
        y, x = np.concatenate(ys), np.concatenate(xs)
        out[era] = {"auc": round(float(roc_auc_score(y, x)), 4), "n_bars": int(len(y))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", action="store_true")
    a = ap.parse_args(argv)
    from research.wfilter import scores as WS
    from research.wfilter.judge import EARLY

    if a.scores:
        WS.run(SET, label=LABEL, out=OUT, offline_pnl=False)
    from _burst_sizer import placebo_u

    tab = pd.read_feather(OUT / f"scores_{TAG}.feather")
    tab["date"] = pd.to_datetime(tab["date"], utc=True)
    thr = json.loads((OUT / f"thresholds_{TAG}.json").read_text())
    plan_tr = {f["fold_id"]: f["train_timerange"] for f in
               json.loads((STRAT / "evaluation" / "folds" / f"plan_{CONTROL}.json").read_text())["folds"]}
    e = control_entries()
    e = e.merge(tab[["pair", "date", "score"]], left_on=["pair", "signal"], right_on=["pair", "date"], how="left")
    sc = e.score.to_numpy(float)
    ts = ((e.signal - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy(np.int64)
    arms = {"xs_bar": bar_weights(e, np.nan_to_num(sc, nan=np.nanmedian(sc))),
            "xs_size": size_weights(e, sc, thr, plan_tr)}
    for k, seed in enumerate(PLACEBO_SEEDS, 1):
        key = np.empty(len(e))
        for p, g in e.groupby("pair"):
            key[g.index] = placebo_u(p, ts[g.index], seed)
        arms[f"xsp{k:02d}"] = bar_weights(e, key)
    OUT.mkdir(parents=True, exist_ok=True)
    sha = {}
    for arm, w in arms.items():
        p = OUT / f"weights_{arm}.feather"
        pd.DataFrame({"pair": e.pair, "date": e.signal, "weight": w.astype(float)}).to_feather(p)
        sha[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    sha[f"scores_{TAG}.feather"] = hashlib.sha256((OUT / f"scores_{TAG}.feather").read_bytes()).hexdigest()
    (OUT / "tables.json").write_text(json.dumps(sha, indent=1) + "\n")
    multi = e.groupby("signal").size()
    print(f"   entries {len(e)}, no score {int(np.isnan(sc).sum())}, multi-entry bars {(multi > 1).sum()} "
          f"({multi[multi > 1].sum()} entries); xs_size hi share {(arms['xs_size'] > 1).mean():.3f}")
    folds = [dict(f, era="early" if f["fold_id"] in EARLY else "late") for f in WS.plan_folds(CONTROL)]
    ll = leadlag(folds)
    (OUT / "leadlag.json").write_text(json.dumps(ll, indent=1) + "\n")
    print("   lead-lag diagnostic", ll)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(STRAT / "NNNC"))
    sys.exit(main())
