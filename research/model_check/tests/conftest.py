"""Synthetic walk-forward worlds for the 057 instrument tests (quickstart Scenario 1). No MLX, no freqtrade.

A world: P pairs of 15m bars; folds f00 (excluded), f01-f02 (early), f03-f04 (late), 30-day test windows,
anchored training from day 0. Inputs: in__a carries part of the target, in__b is noise. The own target is
in__a + z (z unobservable from the inputs); the realised forward return is 0.001 x target + noise. A model's
prediction is built from the target with noise, so a "skilled" model knows z and beats the linear baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from research.model_check.core.folds import folds_for
from research.model_check.core.spec import ModelSpec


START = pd.Timestamp("2023-01-01", tz="UTC")
H = 4
FOLD_DAYS, FIRST_TEST = 30, 60
ERAS = {"f00": "excluded", "f01": "early", "f02": "early", "f03": "late", "f04": "late"}

PREREG = {"pass_bar": {"version": "057-v1", "beat": ["persistence", "linear"]}, "cost_bp": 10.0,
          "short_history_threshold": 0.05, "label_agreement_min": 0.995, "collapse_ratio": 0.01,
          "replay": {"bars": 200, "tol": 1e-5}}


def plan() -> dict:
    folds = []
    for i in range(5):
        ts = START + pd.Timedelta(days=FIRST_TEST + FOLD_DAYS * i)
        te = ts + pd.Timedelta(days=FOLD_DAYS)
        tr_end = ts - pd.Timedelta(days=1)
        folds.append({"fold_id": f"f{i:02d}", "train_start": str(START.date()), "train_end": str(tr_end.date()),
                      "test_start": str(ts.date()), "test_end": str(te.date())})
    return {"run_id": "synthetic", "folds": folds}


def spec(task: str = "regression") -> ModelSpec:
    return ModelSpec(family="synthetic", model_class="Synth", plan="synthetic", task=task, horizon=H, heads=("y",),
                     input_columns=("a", "b"), traded_class="buy" if task == "classification" else None)


def world(pred: str = "skilled", pairs: int = 3, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    rng = np.random.default_rng(seed)
    days = FIRST_TEST + FOLD_DAYS * 5
    dates = pd.date_range(START, periods=days * 96, freq="15min")
    frames = []
    for p in range(pairs):
        n = len(dates)
        a, b, z = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
        target = a + z
        fwd = 0.001 * target + rng.normal(0, 0.003, n)
        if pred == "skilled":
            pr = target + rng.normal(0, 0.5, n)
        elif pred == "noise":
            pr = rng.normal(size=n)
        elif pred == "constant":
            pr = np.full(n, 0.1)
        else:
            raise ValueError(pred)
        frames.append(pd.DataFrame({"date": dates, "pair": f"P{p}", "in__a": a, "in__b": b, "target__y": target,
                                    "fwd_ret": fwd, "persist": rng.normal(size=n), "pred__y": pr}))
    full = pd.concat(frames, ignore_index=True)
    folds = folds_for([plan()], ERAS)
    parts = []
    for f in folds:
        g = full[f.test_mask(full["date"])].copy()
        g["fold_key"], g["era"] = f.key, f.era
        parts.append(g)
    table = pd.concat(parts, ignore_index=True)
    train = full.drop(columns=["pred__y"])
    return table, train, folds


def permitted_scaler(folds) -> dict:
    return {f.key: [{"kind": "fixed_input_scaler", "file": "main_scaler.pkl", "hash": "x", "shared": True,
                     "fit_span": {"fit_start": "2023-01-01", "fit_end": "2023-07-30"}, "columns": ["a", "b"],
                     "center": [0.0, 0.0], "scale": [1.0, 1.0], "fold_center": [0.01, 0.0],
                     "fold_scale": [1.0, 1.02]}] for f in folds}


def replay_ok(folds) -> dict:
    return {f.key: {"bars": 300, "max_abs_diff": 0.0, "pass": True} for f in folds}


@pytest.fixture
def prereg() -> dict:
    return dict(PREREG)
