"""057 model check: score the model and every baseline on the same bars (FR-005, FR-006, FR-008).

Input is the scored table: one row per (pair, test bar) of every non-void fold, with
  date, pair, fold_id, era, fwd_ret, pred__<head>, target__<head>, base__<baseline>__<head>
and optional state__<name> (bool), short_warmup (bool), candidate (bool) columns.

Primary metric: rank_ic (regression) / auc (classification); balanced accuracy for both. Outcomes: `own_target`
(target__<head>) and `fwd_ret`. Per fold and per era, with CIs; paired model-minus-baseline per era. Views beyond
`all` (states, pairs, warm-up, candidate) are scored by `view_rows`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from research.model_check.core import baselines as B
from research.model_check.core.stats import Days, score_ci


OUTCOMES = ("fwd_ret", "own_target")


def primary(task: str) -> str:
    return "rank_ic" if task == "regression" else "auc"


def scorers(head: str) -> dict[str, str]:
    return {"model": f"pred__{head}", **{b: f"base__{b}__{head}" for b in B.ALL}}


def _outcome(t: pd.DataFrame, head: str, outcome: str) -> np.ndarray:
    return t["fwd_ret" if outcome == "fwd_ret" else f"target__{head}"].to_numpy(float)


def _block(t: pd.DataFrame, head: str, task: str, draws: int, seed: int) -> dict:
    """{outcome: {scorer: {primary, bal_acc}, model_minus_<b>: {...}}} for the rows in t."""
    days = Days.of(t["date"], draws, seed)
    out = {}
    for oc in OUTCOMES:
        y = _outcome(t, head, oc)
        res = {}
        for name, col in scorers(head).items():
            s = t[col].to_numpy(float) if col in t else np.full(len(t), np.nan)
            res[name] = {primary(task): score_ci(days, s, y, primary(task)),
                         "bal_acc": score_ci(days, s, y, "bal_acc", B.threshold(name, task))}
        m = t[f"pred__{head}"].to_numpy(float)
        for b in ("persistence", "linear", "tree"):
            col = f"base__{b}__{head}"
            if col in t:
                res[f"model_minus_{b}"] = score_ci(days, m, y, primary(task), B.threshold("model", task),
                                                   against=(t[col].to_numpy(float), B.threshold(b, task)))
        out[oc] = res
    return out


def skill(table: pd.DataFrame, head: str, task: str, draws: int = 2000, seed: int = 1) -> dict:
    """{'eras': {era: block}, 'folds': {fold_key: block}} (eras pooled over their folds)."""
    eras = {e: _block(g, head, task, draws, seed) for e, g in table.groupby("era", sort=True)}
    folds = {k: _block(g, head, task, draws, seed) for k, g in table.groupby("fold_key", sort=True)}
    return {"eras": eras, "folds": folds}


def view_rows(table: pd.DataFrame, head: str, task: str, draws: int = 2000, seed: int = 1) -> dict:
    """Primary-metric skill vs fwd_ret per era within each registered view (FR-010, FR-016b): state__* values,
    per pair, short_warmup on/off, candidate bars. Unavailable views are reported as such."""
    m = primary(task)
    out: dict = {}
    cols = [c for c in table.columns if c.startswith("state__")]
    views = [(c[len("state__"):], c) for c in cols] + [("short_warmup", "short_warmup"), ("candidate", "candidate"),
                                                         ("pair", "pair")]
    for name, col in views:
        if col not in table or table[col].isna().all():
            out[name] = "unavailable"
            continue
        res = {}
        for era, g in table.groupby("era", sort=True):
            days = Days.of(g["date"], draws, seed)
            y = g["fwd_ret"].to_numpy(float)
            p = g[f"pred__{head}"].to_numpy(float)
            res[era] = {}
            for val in sorted(g[col].dropna().unique(), key=str):
                mask = (g[col] == val).to_numpy()
                res[era][f"{name}={val}"] = score_ci(days, np.where(mask, p, np.nan), y, m)
        out[name] = res
    return out
