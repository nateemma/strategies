"""057 M1 (specs/057-model-check/plan.md, Constitution Check XI): how far would each NNPredict fold's inputs move if
the global saved_data/main_scaler.pkl were refitted on that fold's training span only? Descriptive, CPU, no model.

Frames are built as Framework/CreateScalers.py builds the global's: DataframePopulator MINIMAL indicators per pair,
pooled over the ten walk-forward pairs; cleaning as FeatureNormalizer (inf -> 0, NaN -> 0); RobustScaler (25, 75)
on the global scaler's own columns. Per fold (plan_tgt_raw16.json train/test timeranges):
  centre_shift_iqr  (global centre - fold centre) / fold scale
  scale_ratio       global scale / fold scale
  clip shares       share of |scaled| > 10 on the fold's train and test bars under each scaler
plus the end date whose expanding-history fit best matches the global (what span the global probably saw).

    PYTHONPATH=. ../../.venv/bin/python -m research.model_check.scaler_shift
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

STRAT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STRAT))
from utils.DataframePopulator import DataframePopulator, DatasetType  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = STRAT.parent / "data" / "binanceus"
PLAN = STRAT / "evaluation" / "folds" / "plan_tgt_raw16.json"
PAIRS = ["ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT"]
OUT = HERE / "scaler_shift.json"


def ts(s: str, end: bool = False) -> pd.Timestamp:
    t = pd.Timestamp(s, tz="UTC")
    return t + pd.Timedelta(days=1) - pd.Timedelta(minutes=15) if end else t


def pooled(cols: list[str]) -> pd.DataFrame:
    out = []
    for p in PAIRS:
        df = pd.read_feather(DATA / f"{p}_USDT-15m.feather")
        df = DataframePopulator().add_indicators(df, dataset_type=DatasetType.MINIMAL)
        x = df[cols].replace([np.inf, -np.inf], 0).fillna(0)
        out.append(x.assign(date=df["date"].to_numpy(), pair=p))
    return pd.concat(out, ignore_index=True)


def clip_share(x: np.ndarray, c: np.ndarray, s: np.ndarray) -> float:
    return float((np.abs((x - c) / s) > 10).any(axis=1).mean()) if len(x) else float("nan")


def main() -> int:
    g = pickle.load(open(STRAT / "saved_data" / "main_scaler.pkl", "rb"))
    cols = list(g.feature_names_in_)
    d = pooled(cols)
    folds = json.loads(PLAN.read_text())["folds"]
    rows = {}
    for f in folds:
        a, b = f["train_timerange"].split("-")
        ta, tb = f["test_timerange"].split("-")
        tr = d[(d.date >= ts(a)) & (d.date <= ts(b, True))]
        te = d[(d.date >= ts(ta)) & (d.date <= ts(tb, True))]
        fs = RobustScaler().fit(tr[cols])
        rows[f["fold_id"]] = {
            "train": f["train_timerange"], "test": f["test_timerange"], "n_train": len(tr), "n_test": len(te),
            "centre_shift_iqr": dict(zip(cols, np.round((g.center_ - fs.center_) / fs.scale_, 4).tolist())),
            "scale_ratio": dict(zip(cols, np.round(g.scale_ / fs.scale_, 4).tolist())),
            "max_abs_centre_shift_iqr": round(float(np.max(np.abs((g.center_ - fs.center_) / fs.scale_))), 4),
            "max_abs_log_scale_ratio": round(float(np.max(np.abs(np.log(g.scale_ / fs.scale_)))), 4),
            "clip_share_train": {"global": clip_share(tr[cols].to_numpy(), g.center_, g.scale_),
                                 "fold": clip_share(tr[cols].to_numpy(), fs.center_, fs.scale_)},
            "clip_share_test": {"global": clip_share(te[cols].to_numpy(), g.center_, g.scale_),
                                "fold": clip_share(te[cols].to_numpy(), fs.center_, fs.scale_)}}
        print(f["fold_id"], rows[f["fold_id"]]["max_abs_centre_shift_iqr"], rows[f["fold_id"]]["max_abs_log_scale_ratio"],
              rows[f["fold_id"]]["clip_share_test"], flush=True)
    fit = {}
    for end in pd.date_range("2022-06-30", "2026-11-16", freq="MS", tz="UTC"):
        s = RobustScaler().fit(d.loc[d.date < end, cols])
        fit[str(end.date())] = float(np.sum(((g.center_ - s.center_) / g.scale_) ** 2 + np.log(g.scale_ / s.scale_) ** 2))
    best = min(fit, key=fit.get)
    doc = {"columns": cols, "global": {"center": dict(zip(cols, g.center_.round(6).tolist())),
                                        "scale": dict(zip(cols, g.scale_.round(6).tolist())),
                                        "file_mtime": "2026-09-10 18:11 local"},
           "best_matching_expanding_fit_end": best, "best_match_distance": round(fit[best], 8),
           "match_distance_by_end": {k: round(v, 6) for k, v in fit.items()}, "folds": rows}
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print("best matching fit end", best, round(fit[best], 8))
    return 0


if __name__ == "__main__":
    sys.exit(main())
