"""057 model check: from the prediction table + training frame to scores, instrument checks and the verdict.

Family-agnostic: everything model-specific arrives as columns (table/train) or as adapter-supplied provenance,
replay and label-agreement results. Used by the CLI's `score` / `card` steps and by the synthetic-model tests.

table  one row per (pair, test bar) of the declared folds: date, pair, fold_key, era, fwd_ret, persist,
       pred__<head>, target__<head>, in__<col>..., optional state__*, short_warmup, candidate
train  per pair full history: date, pair, persist, target__<head>, in__<col>... (baselines' training rows)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from research.model_check.core import baselines as B
from research.model_check.core import instrument as INS
from research.model_check.core.folds import JUDGED, Fold
from research.model_check.core.scoring import primary, skill, view_rows
from research.model_check.core.spec import ModelSpec
from research.model_check.core.stats import Days, calibration_slope, decile_table
from research.model_check.core.verdict import judge


def add_baselines(table: pd.DataFrame, train: pd.DataFrame, folds: list[Fold], spec: ModelSpec) -> tuple[pd.DataFrame, dict]:
    t = table.copy()
    inputs = [f"in__{c}" for c in spec.input_columns]
    recs: dict = {}
    for f in folds:
        m = (t["fold_key"] == f.key).to_numpy()
        if not m.any():
            continue
        for h in spec.heads:
            preds, rec = B.fit_predict(train, t.loc[m], f, task=spec.task, horizon=spec.horizon,
                                       minutes=spec.timeframe_minutes, target=f"target__{h}", inputs=inputs,
                                       pred=f"pred__{h}")
            for k, v in preds.items():
                col = f"base__{k}__{h}"
                if col not in t:
                    t[col] = np.nan
                t.loc[m, col] = v
            recs.setdefault(f.key, {})[h] = rec
    return t, recs


def evaluate(table: pd.DataFrame, train: pd.DataFrame, folds: list[Fold], spec: ModelSpec, prereg: dict, *,
             provenance: dict[str, list[dict]] | None = None, replay: dict[str, dict] | None = None,
             label_agreement: float | None = None, training_records: dict | None = None,
             draws: int = 2000, seed: int = 1) -> dict:
    thr = prereg.get("short_history_threshold", 0.05)
    by_key = {f.key: f for f in folds}
    # --- XI artefacts: void folds are excluded before anything is scored
    arte = {k: INS.artefacts((provenance or {}).get(k, []), f, thr) for k, f in by_key.items()}
    void = sorted(k for k, a in arte.items() if a["void_reasons"])
    t = table[~table["fold_key"].isin(void) & (table["era"] != "excluded")].reset_index(drop=True)
    t, fit_records = add_baselines(t, train, [by_key[k] for k in sorted(set(t["fold_key"]))], spec)
    out = {"spec": {k: v for k, v in spec.__dict__.items()}, "heads": {}, "void_folds": void,
           "void_reasons": {k: arte[k]["void_reasons"] for k in void},
           "artefacts": {k: a["artefacts"] for k, a in arte.items()},
           "short_history_folds": sorted(k for k, a in arte.items() if a["short_history"]),
           "baseline_fits": fit_records}
    for h in spec.heads:
        sk = skill(t, h, spec.task, draws, seed)
        inst = INS.null_and_positive(sk["eras"], spec.task, h)
        inst["replay_agreement"] = replay or {}
        inst["label_agreement"] = label_agreement
        inst["label_agreement_min"] = prereg.get("label_agreement_min", 0.995)
        inst["collapsed"] = {k: INS.collapsed(g[f"pred__{h}"].to_numpy(float), g[f"target__{h}"].to_numpy(float),
                                              prereg.get("collapse_ratio", 0.01)) for k, g in t.groupby("fold_key")}
        inst["collapsed_folds"] = sorted(k for k, v in inst["collapsed"].items() if v["collapsed"])
        inst["warmup"] = {k: {"short_warmup_share": INS.warmup_share(g)} for k, g in t.groupby("fold_key")}
        econ = {}
        for era, g in t.groupby("era"):
            days = Days.of(g["date"], draws, seed)
            econ[era] = decile_table(days, g[f"pred__{h}"].to_numpy(float), 1e4 * g["fwd_ret"].to_numpy(float),
                                     g["fold_key"].to_numpy(), prereg.get("cost_bp", 10.0))
        health = {k: {**inst["collapsed"][k],
                      "calib_slope": calibration_slope(g[f"pred__{h}"].to_numpy(float), g["fwd_ret"].to_numpy(float)),
                      **((training_records or {}).get(k) or {"loss_gap": "unavailable", "stop_epoch": "unavailable"})}
                  for k, g in t.groupby("fold_key")}
        out["heads"][h] = {"primary_metric": primary(spec.task), "skill": sk, "instrument": inst, "economic": econ,
                           "views": view_rows(t, h, spec.task, draws, seed), "training_health": health,
                           "verdict": judge(sk["eras"], inst, spec.task, prereg["pass_bar"])}
    out["n_bars"] = {era: int((t["era"] == era).sum()) for era in sorted(t["era"].unique())}
    out["judged_eras"] = list(JUDGED)
    return out
