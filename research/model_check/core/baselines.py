"""057 model check: baselines on exactly the model's bars and inputs (FR-007, research.md R4).

Fitted baselines (linear, tree, null) are fitted per fold on that fold's purged training span only (Constitution XI),
on the model's own target, sampled every `horizon` bars per pair (non-overlapping labels; keeps fitting CPU-cheap).
Persistence and the positive control are not fitted. All seeds fixed.

  persistence       the past return over the horizon (`persist` column); its sign for balanced accuracy
  linear            ridge (alpha 1) / logistic (C 1) on inputs standardised on the training span
  tree              histogram gradient boosting, 200 iterations, depth 3, learning rate 0.05, seed 1
  null              the MODEL's own test predictions with whole calendar days permuted within the fold (instrument
                    liveness: same prediction distribution, alignment with outcomes broken). A fitted model on
                    permuted labels is NOT used: rank metrics ignore scale, so its tiny random coefficients still
                    project onto informative inputs and can show strong 'skill' (found by test_instrument, 057)
  positive_control  own target + N(0, (3 x sd(target))^2), seed 1 (instrument sensitivity)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from research.model_check.core.folds import Fold
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FITTED = ("linear", "tree")
ALL = ("persistence", *FITTED, "null", "positive_control")
SEED = 1
MIN_TRAIN = 200


def day_permute(y: np.ndarray, dates: pd.Series, rng) -> np.ndarray:
    """research/zlema_oracle/predict.py:day_permute: shuffle whole calendar days of labels."""
    day = pd.to_datetime(dates, utc=True).dt.floor("D").to_numpy()
    starts = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    blocks = np.split(y, starts[1:])
    return np.concatenate([blocks[k] for k in rng.permutation(len(blocks))])


def _model(kind: str, task: str):
    if kind in ("linear", "null"):
        est = Ridge(alpha=1.0) if task == "regression" else LogisticRegression(C=1.0, max_iter=1000)
        return make_pipeline(StandardScaler(), est)
    if task == "regression":
        return HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=0.05, random_state=SEED)
    return HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=0.05, random_state=SEED)


def training_rows(train: pd.DataFrame, fold: Fold, horizon: int, minutes: int, target: str,
                  inputs: list[str]) -> pd.DataFrame:
    t = train[fold.train_mask(train["date"], horizon, minutes)]
    t = t.dropna(subset=[target, *inputs])
    # every horizon-th bar per pair: labels do not overlap
    t = t.sort_values(["pair", "date"])
    t = t[t.groupby("pair").cumcount() % horizon == 0]
    return t.sort_values(["date", "pair"]).reset_index(drop=True)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, fold: Fold, *, task: str, horizon: int, minutes: int,
                target: str, inputs: list[str], pred: str) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Predictions of every baseline on `test` rows (aligned to test.index) and a fit record per baseline."""
    preds: dict[str, np.ndarray] = {}
    rec: dict[str, dict] = {}
    n = len(test)
    preds["persistence"] = test["persist"].to_numpy(float) if "persist" in test else np.full(n, np.nan)
    rec["persistence"] = {"status": "ok" if "persist" in test else "unavailable:no_persist_column"}
    y_te = test[target].to_numpy(float)
    rng = np.random.default_rng(SEED)
    preds["positive_control"] = y_te + rng.normal(0.0, 3.0 * np.nanstd(y_te), n)
    rec["positive_control"] = {"status": "ok", "noise_sd_over_target_sd": 3.0, "seed": SEED}
    order = np.lexsort((test["pair"].to_numpy(), test["date"].to_numpy()))
    perm = np.empty(n)
    perm[order] = day_permute(test[pred].to_numpy(float)[order], test["date"].iloc[order].reset_index(drop=True),
                              np.random.default_rng(SEED))
    preds["null"] = perm
    rec["null"] = {"status": "ok", "kind": "model predictions, calendar days permuted within the fold", "seed": SEED}
    tr = training_rows(train, fold, horizon, minutes, target, inputs)
    X_te = test[inputs].to_numpy(float)
    ok_te = np.isfinite(X_te).all(axis=1)
    for kind in FITTED:
        base = {"n_train": len(tr), "train_end": str(tr["date"].max()) if len(tr) else None,
                "purge_cut": str(fold.purge_cut(horizon, minutes)), "seed": SEED}
        y = tr[target].to_numpy(float)
        if task == "classification":
            y = (y > 0).astype(int)
        if len(tr) < MIN_TRAIN or len(np.unique(y)) < 2:
            preds[kind] = np.full(n, np.nan)
            rec[kind] = {**base, "status": "unavailable:too_few_training_rows"}
            continue
        est = _model(kind, task).fit(tr[inputs].to_numpy(float), y)
        out = np.full(n, np.nan)
        if ok_te.any():
            out[ok_te] = est.predict_proba(X_te[ok_te])[:, 1] if task == "classification" else est.predict(X_te[ok_te])
        preds[kind] = out
        rec[kind] = {**base, "status": "ok"}
    return preds, rec


def threshold(scorer: str, task: str) -> float:
    """balanced-accuracy cut: probabilities at 0.5 for classifiers' model / fitted baselines, else the sign."""
    if task == "classification" and scorer in ("model", "linear", "tree", "null", "positive_control"):
        return 0.5
    return 0.0
