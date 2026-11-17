"""057 model check: the instrument checks (FR-012 to FR-017, FR-016a/b). Refuse rather than report a wrong verdict.

  null_at_chance                 the null (model predictions, days permuted) CI vs fwd_ret contains chance in every
                                 judged era ("unavailable" for a constant model: not a failure)
  positive_control_above_chance  the positive control's CI vs fwd_ret excludes chance (above) in every judged era
  replay_agreement               stored vs live re-predicted first bars of each fold: >= replay bars, max |diff| <= tol
  label_agreement                adapter label vs the model's training label: share agreeing >= label_agreement_min
  artefacts (XI 1.2.0)           a shared fixed input scaler is permitted (shift reported, SHORT_HISTORY flagged);
                                 any other shared fitted artefact, or one fitted over the fold's test window -> VOID
  warmup                         share of test bars whose causal inputs had less history than training used
  collapsed                      per-fold prediction sd < collapse_ratio x target sd
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from research.model_check.core.folds import JUDGED, Fold
from research.model_check.core.stats import CHANCE


NULL_Z = 3.29   # two-sided 0.001


def null_and_positive(skill_eras: dict, task: str, head: str) -> dict:
    m = "rank_ic" if task == "regression" else "auc"
    chance = CHANCE[m]
    null, pos = {}, {}
    for era in JUDGED:
        b = skill_eras.get(era, {}).get("fwd_ret")
        if b is None:
            null[era] = pos[era] = None
            continue
        v, (lo, hi) = b["null"][m]["value"], b["null"][m]["ci"]
        # unavailable (e.g. a collapsed, constant model): reported, not an instrument failure. One permutation's IC is
        # itself a chance draw, so the null is judged two-sided at 0.001 (|value - chance| < 3.29 bootstrap SE, SE
        # from the 95% CI width): a broken pipeline shows a huge IC; ordinary permutation noise refuses ~0.1% of eras
        if not (np.isfinite(lo) and np.isfinite(v)):
            null[era] = "unavailable"
        else:
            se = (hi - lo) / (2 * 1.96)
            null[era] = bool(se > 0 and abs(v - chance) < NULL_Z * se)
        plo = b["positive_control"][m]["ci"][0]
        pos[era] = bool(np.isfinite(plo) and plo > chance)
    return {"null_at_chance": null, "positive_control_above_chance": pos}


def replay_agreement(stored: pd.DataFrame, replay: pd.DataFrame, col: str, min_bars: int, tol: float) -> dict:
    m = stored[["date", "pair", col]].merge(replay[["date", "pair", col]], on=["date", "pair"], suffixes=("", "_r"))
    d = np.abs(m[col].to_numpy(float) - m[f"{col}_r"].to_numpy(float))
    both_nan = np.isnan(m[col].to_numpy(float)) & np.isnan(m[f"{col}_r"].to_numpy(float))
    d = np.where(both_nan, 0.0, d)
    mx = float(np.nanmax(d)) if len(d) else float("nan")
    return {"bars": len(m), "max_abs_diff": mx, "pass": bool(len(m) >= min_bars and np.isfinite(mx) and mx <= tol)}


def label_agreement(adapter_label: np.ndarray, trained_label: np.ndarray, atol: float = 1e-6) -> float:
    a, b = np.asarray(adapter_label, float), np.asarray(trained_label, float)
    same = np.isclose(a, b, atol=atol, rtol=0) | (np.isnan(a) & np.isnan(b))
    return round(float(same.mean()), 6) if len(a) else float("nan")


def artefacts(prov: list[dict], fold: Fold, short_history_threshold: float) -> dict:
    """XI 1.2.0 classification of one fold's fitted artefacts. Each provenance dict: kind ('fixed_input_scaler' |
    'other'), shared, fit_span ({'fit_start', 'fit_end'} or a text record), columns, center, scale, and for a fixed
    input scaler fold_center / fold_scale = the same statistics refitted on the fold's training span."""
    rows, void, shifts = [], [], []
    for a in prov:
        span = a.get("fit_span") or {}
        end = pd.Timestamp(span["fit_end"]) if isinstance(span, dict) and _is_ts(span.get("fit_end")) else None
        if end is not None and end.tzinfo is None:
            end = end.tz_localize("UTC")
        over_test = end is not None and end >= fold.test_start
        r = {"kind": a["kind"], "file": a.get("file"), "hash": a.get("hash"), "shared": bool(a.get("shared")),
             "fit_span": span, "fitted_over_test_window": bool(over_test) if end is not None else "unknown",
             "hash_matches_current": a.get("hash_matches_current", "unknown")}
        if a.get("hash_matches_current") is False:
            void.append(f"{a.get('file')}: file changed since the model was trained (manifest hash mismatch)")
        if a["kind"] == "fixed_input_scaler":
            if not span:
                void.append(f"{a.get('file')}: fixed input scaler without a fit-span record (XI 1.2.0)")
            if a.get("fold_center") is not None:
                c, s = np.asarray(a["center"], float), np.asarray(a["scale"], float)
                fc, fs = np.asarray(a["fold_center"], float), np.asarray(a["fold_scale"], float)
                shift = (c - fc) / np.where(fs == 0, np.nan, fs)
                ratio = s / np.where(fs == 0, np.nan, fs)
                r["centre_shift_iqr"] = dict(zip(a["columns"], np.round(shift, 5).tolist()))
                r["scale_ratio"] = dict(zip(a["columns"], np.round(ratio, 5).tolist()))
                r["max_abs_centre_shift"] = round(float(np.nanmax(np.abs(shift))), 5)
                r["max_abs_log_scale_ratio"] = round(float(np.nanmax(np.abs(np.log(ratio)))), 5)
                shifts.append(r["max_abs_centre_shift"])
        elif a.get("shared") or over_test:
            void.append(f"{a.get('file')}: {a['kind']} artefact shared across folds or fitted over the test window")
        rows.append(r)
    mx = max(shifts) if shifts else 0.0
    return {"artefacts": rows, "void_reasons": void, "short_history": bool(mx > short_history_threshold),
            "max_abs_centre_shift": mx}


def _is_ts(v) -> bool:
    try:
        pd.Timestamp(v)
        return v is not None
    except (ValueError, TypeError):
        return False


def warmup_share(t: pd.DataFrame) -> float:
    return round(float(t["short_warmup"].mean()), 5) if "short_warmup" in t and len(t) else float("nan")


def collapsed(pred: np.ndarray, target: np.ndarray, ratio: float) -> dict:
    ps, ts = float(np.nanstd(pred)), float(np.nanstd(target))
    return {"pred_sd": round(ps, 8), "target_sd": round(ts, 8),
            "collapsed": bool(not np.isfinite(ps) or ps < ratio * ts)}
