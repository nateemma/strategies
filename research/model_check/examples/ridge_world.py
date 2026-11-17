"""057 worked example (docs/MODEL_CHECK.md): a stand-in for YOUR model, no freqtrade or MLX needed.

`make(dir)` writes, under `dir`:
  data/<PAIR>.parquet         15m OHLCV plus one exogenous column `flow` (think: order-flow imbalance) that leads
                              returns a little -- the kind of NEW information the check should credit
  plan.json                   a walk-forward plan: anchored training from day 0, six 30-day test folds
  models/<fold>.json          the fold's fitted model (standardiser + ridge coefficients), trained on its own span
  predictions/<fold>.parquet  the fold's out-of-sample predictions on its test window
  training_targets.parquet    the targets the models were trained on (for the label-agreement check)

The model: ridge regression of the 16-bar forward log return on four causal features (FEATURES). This is what a user
already has before running the check; the check itself never trains.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = ("AAA/USDT", "BBB/USDT", "CCC/USDT")
H = 16
FEATURES = ("ret_4", "ret_16", "vol_16", "flow")
START, DAYS, FIRST_TEST, FOLD_DAYS, N_FOLDS = pd.Timestamp("2024-01-01", tz="UTC"), 300, 120, 30, 6


def prices(pair: str) -> pd.DataFrame:
    rng = np.random.default_rng(PAIRS.index(pair) + 101)
    d = pd.date_range(START, periods=DAYS * 96, freq="15min")
    flow = np.zeros(len(d))
    e = rng.normal(size=len(d))
    for i in range(1, len(d)):                      # persistent latent flow
        flow[i] = 0.97 * flow[i - 1] + 0.25 * e[i]
    r = 0.0002 * flow + rng.normal(0, 0.003, len(d))
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.r_[close[0], close[:-1]]
    noise = np.abs(rng.normal(0, 0.001, len(d)))
    return pd.DataFrame({"date": d, "open": open_, "high": np.maximum(open_, close) * (1 + noise),
                         "low": np.minimum(open_, close) * (1 - noise), "close": close, "volume": 1000.0,
                         "flow": flow + rng.normal(0, 0.3, len(d))})


def features(df: pd.DataFrame) -> pd.DataFrame:
    lc = np.log(df["close"].astype(float))
    out = pd.DataFrame({"ret_4": lc - lc.shift(4), "ret_16": lc - lc.shift(16),
                        "vol_16": lc.diff().rolling(16).std(), "flow": df["flow"].astype(float)})
    return out


def target(df: pd.DataFrame) -> np.ndarray:
    """the model's training target: log(close[t+16] / open[t+1])."""
    o, c = df["open"].to_numpy(float), df["close"].to_numpy(float)
    y = np.full(len(df), np.nan)
    y[: len(df) - H] = np.log(c[H:] / o[1: len(df) - H + 1])
    return y


def folds() -> list[dict]:
    out = []
    for i in range(N_FOLDS):
        ts = START + pd.Timedelta(days=FIRST_TEST + FOLD_DAYS * i)
        out.append({"fold_id": f"f{i:02d}", "train_start": str(START.date()),
                    "train_end": str((ts - pd.Timedelta(days=1)).date()), "test_start": str(ts.date()),
                    "test_end": str((ts + pd.Timedelta(days=FOLD_DAYS)).date())})
    return out


def predict(model: dict, X: np.ndarray) -> np.ndarray:
    z = (X - np.asarray(model["mean"])) / np.asarray(model["sd"])
    return z @ np.asarray(model["coef"]) + model["intercept"]


def make(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for sub in ("data", "models", "predictions"):
        (root / sub).mkdir(exist_ok=True)
    frames, targets = {}, []
    for p in PAIRS:
        df = prices(p)
        df.to_parquet(root / "data" / f"{p.replace('/', '_')}.parquet")
        X = features(df)
        frames[p] = (df, X, target(df))
        targets.append(pd.DataFrame({"date": df["date"], "pair": p, "y": frames[p][2]}))
    pd.concat(targets).to_parquet(root / "training_targets.parquet")
    plan = {"run_id": "ridge_example", "base_strategy": "RidgeExample", "folds": folds()}
    (root / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    for f in plan["folds"]:
        tr_end = pd.Timestamp(f["train_end"], tz="UTC")
        purge = pd.Timestamp(f["test_start"], tz="UTC") - pd.Timedelta(minutes=15 * H)
        Xs, ys = [], []
        for df, X, y in frames.values():
            m = ((df["date"] <= tr_end) & (df["date"] < purge)).to_numpy() & np.isfinite(y) & X.notna().all(axis=1).to_numpy()
            Xs.append(X.to_numpy(float)[m])
            ys.append(y[m])
        Xa, ya = np.vstack(Xs), np.concatenate(ys)
        mean, sd = Xa.mean(axis=0), Xa.std(axis=0)
        Z = (Xa - mean) / sd
        coef = np.linalg.solve(Z.T @ Z + 1.0 * np.eye(Z.shape[1]), Z.T @ (ya - ya.mean()))
        model = {"mean": mean.tolist(), "sd": sd.tolist(), "coef": coef.tolist(), "intercept": float(ya.mean()),
                 "fit_start": f["train_start"], "fit_end": str(min(tr_end, purge))}
        (root / "models" / f"{f['fold_id']}.json").write_text(json.dumps(model, indent=1) + "\n")
        rows = []
        for p, (df, X, _) in frames.items():
            m = ((df["date"] >= pd.Timestamp(f["test_start"], tz="UTC")) &
                 (df["date"] < pd.Timestamp(f["test_end"], tz="UTC"))).to_numpy()
            rows.append(pd.DataFrame({"date": df["date"][m], "pair": p, "pred": predict(model, X.to_numpy(float)[m])}))
        pd.concat(rows, ignore_index=True).to_parquet(root / "predictions" / f"{f['fold_id']}.parquet")
    return root


if __name__ == "__main__":
    import sys

    print(make(Path(sys.argv[1] if len(sys.argv) > 1 else "research/model_check/examples/_world")))
