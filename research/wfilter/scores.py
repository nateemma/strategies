"""060 range-hit width filter: per-fold score tables and thresholds (preregistration.json). CPU-light.

For each input set and each w_free fold f00..f14, fit 059's tree learner (skill.py `Tree`: HGB 200 / depth 3 /
lr .05) on the fold's purged training rows (059 design: purge 96, stride 4) to predict 059's `range_hit_h8_all`
(class 2 vs rest), then score EVERY bar of the fold's test window (all pairs). The fold's keep threshold is the
median of that same model's scores at the previous fold's control-book signal bars (w_free_b150w; for f00 the last
2022 fold of w_free_y22_b150w) -- bars inside the model's training span, before its test window: causal.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.wfilter.scores [--sets raw8_xa,har]

Writes results/scores_<set>.feather (pair, date, fold_id, score) and results/thresholds_<set>.json
({train_timerange: threshold}) plus results/offline_<set>.json (per fold: kept share and kept-minus-all mean
profit on the fold's own control trades, for the record; no verdict reads it).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")              # before numpy / sklearn load

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time
from pathlib import Path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
STRAT = HERE.parents[1]
LABEL = "range_hit_h8_all"
CONTROL, E0 = "w_free_b150w", "w_free_y22_b150w"


def plan_folds(run_id: str) -> list[dict]:
    p = json.loads((STRAT / "evaluation" / "folds" / f"plan_{run_id}.json").read_text())
    out = []
    for f in p["folds"]:
        tr0, tr1 = f["train_timerange"].split("-")
        te0, te1 = f["test_timerange"].split("-") if "test_timerange" in f else f["timerange"].split("-")
        out.append({"fold_id": f["fold_id"], "era": "early", "train_timerange": f["train_timerange"],
                    "train_start": pd.Timestamp(tr0, tz="UTC"), "test_start": pd.Timestamp(te0, tz="UTC"),
                    "test_end": pd.Timestamp(te1, tz="UTC")})
    return sorted(out, key=lambda f: f["test_start"])


def signal_bars(run_id: str) -> pd.DataFrame:
    from evaluation.pool import pool

    p = json.loads((STRAT / "evaluation" / "folds" / f"plan_{run_id}.json").read_text())
    t = pd.DataFrame(pool(p)["trades"])
    t["signal"] = pd.to_datetime(t["open_date"], utc=True) - pd.Timedelta(minutes=15)
    return t[["fold_id", "pair", "signal", "profit_ratio"]]


def _rows_at(dz, pair_dates: pd.DataFrame):
    """(pair index, bar index) of the given (pair, signal) rows; rows whose bar is absent are dropped."""
    from research.fld import runner as R

    pi, ti, keep = [], [], []
    for i, p in enumerate(dz.pairs):
        sub = pair_dates[pair_dates["pair"] == p]
        if not len(sub):
            continue
        d = pd.DatetimeIndex(R.ohlcv(p)["date"])
        pos = d.get_indexer(pd.DatetimeIndex(sub["signal"]))
        ok = pos >= 0
        pi.append(np.full(ok.sum(), i)); ti.append(pos[ok]); keep.append(sub.index[ok])
    return np.concatenate(pi), np.concatenate(ti), np.concatenate(keep)


def run(set_name: str, label: str = LABEL, out: Path = OUT, offline_pnl: bool = True) -> dict:
    """label / out / offline_pnl: 062 reuses this procedure for dir_mkt_h8_all without computing offline P&L."""
    from research.fld import addendum_repr  # noqa: F401  (har)
    from research.fld import addendum_xa  # noqa: F401  (har_xa)
    from research.fld import builtin  # noqa: F401
    from research.fld import design as DZ
    from research.fld import labels as L
    from research.fld import runner as R
    from research.fld import skill as S

    lab = next(x for x in L.grid(R.prereg()["grid"]) if x.name == label)
    F = DZ.future()
    Tree = S._learners()["tree"]
    folds = plan_folds(CONTROL)
    ctl = signal_bars(CONTROL)
    e0 = signal_bars(E0)
    e0 = e0[e0["fold_id"] == max(e0["fold_id"])]                   # the last 2022 fold
    rows, thr, offline = [], {}, {}
    prev = e0
    for f in folds:
        t0 = time.time()
        dz = DZ.design(set_name, f, F, S.PURGE, S.STRIDE)
        pi_tr, ti_tr = dz.rows("train")
        y = np.concatenate([lab.for_fold(f["fold_id"], F[p])[ti_tr[pi_tr == i]] for i, p in enumerate(dz.pairs)])
        k = y >= 0
        m = Tree().fit(dz.matrix(pi_tr, ti_tr)[k], (y[k] == 2).astype(int))
        for i, p in enumerate(dz.pairs):                            # every bar of the test window
            d = pd.DatetimeIndex(F[p]["date"])
            idx = np.flatnonzero((d >= f["test_start"]) & (d < f["test_end"]))
            s = m.score(dz.X[p][idx])
            rows.append(pd.DataFrame({"pair": p, "date": d[idx], "fold_id": f["fold_id"], "score": s}))
        ppi, pti, _ = _rows_at(dz, prev.reset_index(drop=True))
        thr[f["train_timerange"]] = float(np.median(m.score(dz.matrix(ppi, pti))))
        own = ctl[ctl["fold_id"] == f["fold_id"]].reset_index(drop=True)
        prev = own
        if not offline_pnl:
            print(f"   {set_name} {label} {f['fold_id']}: thr {thr[f['train_timerange']]:.4f} from {len(ppi)} bars "
                  f"({time.time() - t0:.0f} s)", flush=True)
            continue
        opi, oti, oidx = _rows_at(dz, own)
        so = m.score(dz.matrix(opi, oti))
        kept = so >= thr[f["train_timerange"]]
        pr = 1e4 * own.loc[oidx, "profit_ratio"].to_numpy(float)
        offline[f["fold_id"]] = {"threshold_from": int(len(ppi)), "trades": int(len(pr)),
                                 "kept_share": round(float(kept.mean()), 4) if len(pr) else None,
                                 "kept_minus_all_bp": round(float(pr[kept].mean() - pr.mean()), 2) if kept.any() else None,
                                 "seconds": round(time.time() - t0, 1)}
        print(f"   {set_name} {f['fold_id']}: thr {thr[f['train_timerange']]:.4f} from {len(ppi)} bars; "
              f"own {offline[f['fold_id']]}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    tab = pd.concat(rows, ignore_index=True)
    tab["score"] = tab["score"].astype(np.float32)
    tag = set_name if label == LABEL else f"{set_name}__{label}"
    tab.to_feather(out / f"scores_{tag}.feather")
    R.write_json(out / f"thresholds_{tag}.json", thr)
    if offline_pnl:
        R.write_json(out / f"offline_{tag}.json", offline)
    return offline


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="raw8_xa,har")
    a = ap.parse_args(argv)
    for s in a.sets.split(","):
        run(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
