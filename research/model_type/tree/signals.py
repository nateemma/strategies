"""069 model-type check, tree: the per-fold tree score behind `cs_tree` (preregistration.json). ONE fold per process.

The 057 card's tree settings (HistGradientBoostingClassifier: 200 iterations, depth 3, learning rate 0.05, seed 1) on
ARO's own 24 inputs at the bar (after ARO's main scaler) and ARO's own label (target__trading = label == BUY), read
from the cs_aro card's train.parquet. Fitted on every row from train_start to 48 bars (the label horizon) before the
pair's validation-tail start, so the threshold pick on the tail reads bars the tree never fitted, as ARO's threshold
is picked on its own validation tail. Tail start per pair = research/hgb_sizer's rule (the strategy's 0.8 split of
the pair's raw candles in [train_start, test_start), gap-filled between that range's first and last real candle).

Output, user_data/data/model_type_tree/ (not committed; sha256 in the plan's threshold_picks via HGB_fNN.json):
- HGB_fNN.parquet: date, pair, p_buy (the tree's P(BUY)) for every bar from the tail start to the fold's test end
  (NNNC_CS_TREE reads it; the HGB_ prefix is NNNC_CS_HGB's file name);
- signals_fNN.parquet: ARO's test-window signal table ARO_fNN with p_buy replaced by the tree's (instrument tags).

    PYTHONPATH=. ../../.venv/bin/python -m research.model_type.tree.signals --fold f00
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from research.hgb_sizer.signals import ARO_SIGNALS, TRAIN_DATA_SPLIT, raw_dates

STRAT = Path(__file__).resolve().parents[3]
CARD = STRAT / "research" / "model_check" / "runs" / "nnnc__NNNC_CS_ARO__cs_aro" / "train.parquet"
PLAN = STRAT / "evaluation" / "folds" / "plan_cs_tree.json"
OUT = STRAT.parents[1] / "user_data" / "data" / "model_type_tree"
TARGET = "target__trading"
HORIZON = 48                                  # ARO's label horizon (card spec.horizon)
BAR = pd.Timedelta(minutes=15)
TREE = {"max_iter": 200, "max_depth": 3, "learning_rate": 0.05, "random_state": 1}   # = model_check baselines.py


def tail_starts(dates: dict[str, pd.DatetimeIndex], train_start, test_start) -> dict[str, pd.Timestamp]:
    out = {}
    for pair, d in dates.items():
        d = d[(d >= train_start) & (d < test_start)]
        if len(d):
            d = pd.date_range(d[0], d[-1], freq=BAR)          # freqtrade fills only between the range's candles
            out[pair] = d[int(TRAIN_DATA_SPLIT * len(d))]
    return out


def run(fid: str, out: Path = OUT) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier

    f = next(x for x in json.loads(PLAN.read_text())["folds"] if x["fold_id"] == fid)
    t0, t1, t2 = (pd.Timestamp(f[k], tz="UTC") for k in ("train_start", "test_start", "test_end"))
    card = pd.read_parquet(CARD)
    cols = [c for c in card.columns if c.startswith("in__")]
    tails = tail_starts(raw_dates(sorted(card.pair.unique())), t0, t1)
    cut = card.pair.map(tails)
    ok = np.isfinite(card[cols].to_numpy(float)).all(axis=1) & card[TARGET].notna().to_numpy()
    fit = ok & (card.date >= t0).to_numpy() & (card.date < cut - HORIZON * BAR).to_numpy()
    sc = np.isfinite(card[cols].to_numpy(float)).all(axis=1) & (card.date >= cut).to_numpy() & (card.date < t2).to_numpy()
    tr, te = card[fit], card[sc]
    m = HistGradientBoostingClassifier(**TREE).fit(tr[cols].to_numpy(float), tr[TARGET].to_numpy(float) > 0.5)
    tab = pd.DataFrame({"date": te.date.dt.tz_convert("UTC"), "pair": te.pair.astype(str),
                        "p_buy": m.predict_proba(te[cols].to_numpy(float))[:, 1]})
    out.mkdir(parents=True, exist_ok=True)
    tab.to_parquet(out / f"HGB_{fid}.parquet", index=False)
    aro = pd.read_parquet(ARO_SIGNALS / f"ARO_{fid}.parquet")
    d = pd.to_datetime(aro["date"])
    d = d.dt.tz_localize("UTC") if d.dt.tz is None else d.dt.tz_convert("UTC")
    aro = aro.assign(date=d)
    sig = aro.drop(columns="p_buy").merge(tab, on=["date", "pair"], how="left")
    sig.to_parquet(out / f"signals_{fid}.parquet", index=False)
    both = aro.merge(tab, on=["date", "pair"], suffixes=("_aro", "_tree")).dropna(subset=["p_buy_aro", "p_buy_tree"])
    return {"fold": fid, "n_fit": int(len(tr)), "n_scored": int(len(te)), "inputs": cols,
            "fit_positive_rate": round(float(np.mean(tr[TARGET] > 0.5)), 4),
            "tail_starts": {p: str(v) for p, v in sorted(tails.items())},
            "fit_last": {p: str(g.date.max()) for p, g in tr.groupby("pair")},
            "test_rank_corr_with_aro": round(float(both.p_buy_aro.rank().corr(both.p_buy_tree.rank())), 4),
            "signals_missing_score": int(sig.p_buy.isna().sum()),
            "sha256": hashlib.sha256((out / f"HGB_{fid}.parquet").read_bytes()).hexdigest()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", required=True)
    a = ap.parse_args(argv)
    t = time.perf_counter()
    res = run(a.fold)
    res["seconds"] = round(time.perf_counter() - t, 1)
    (OUT / f"HGB_{a.fold}.json").write_text(json.dumps(res, indent=1))
    print(f"{a.fold}: fit {res['n_fit']} rows, scored {res['n_scored']}, rank corr with ARO "
          f"{res['test_rank_corr_with_aro']} ({res['seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
