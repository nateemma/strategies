"""068 forward (preregistration_combo_forward.json): blind read of the combined sizer on the fwd1 window.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.wsizer.forward_combo

Re-weights the existing fwd_width_b150w control trades (no backtest). Writes research/wsizer/forward_combo.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
OUT = HERE / "forward_combo.json"
FWD = "fwd_width_b150w"
W = {1.0: 4 / 3, 0.0: 2 / 3}


def _trades(plans=(FWD,)) -> pd.DataFrame:
    from evaluation.pool import pool

    t = pd.concat([pd.DataFrame(pool(json.loads((STRAT / "evaluation" / "folds" / f"plan_{r}.json").read_text()))["trades"])
                   for r in plans], ignore_index=True)
    t["signal"] = pd.to_datetime(t.open_date, utc=True) - pd.Timedelta(minutes=15)
    t["day"] = pd.to_datetime(t.close_date, utc=True).dt.floor("D")
    return t.reset_index(drop=True)


def range_hit(trades: pd.DataFrame, ctl14: pd.DataFrame) -> tuple[np.ndarray, float, float]:
    """f14's raw8_xa range-hit model (060 procedure) at the forward signal bars; threshold from f14's control bars;
    max |diff| of the refit vs the stored f14 scores"""
    from research.fld import addendum_xa  # noqa: F401
    from research.fld import builtin  # noqa: F401
    from research.fld import design as DZ
    from research.fld import labels as L
    from research.fld import runner as R
    from research.fld import skill as S
    from research.wfilter.scores import CONTROL, LABEL, OUT as WF, _rows_at, plan_folds

    f14 = next(f for f in plan_folds(CONTROL) if f["fold_id"] == "f14")
    lab = next(x for x in L.grid(R.prereg()["grid"]) if x.name == LABEL)
    F = DZ.future()
    dz = DZ.design("raw8_xa", f14, F, S.PURGE, S.STRIDE)
    pi_tr, ti_tr = dz.rows("train")
    y = np.concatenate([lab.for_fold("f14", F[p])[ti_tr[pi_tr == i]] for i, p in enumerate(dz.pairs)])
    k = y >= 0
    m = S._learners()["tree"]().fit(dz.matrix(pi_tr, ti_tr)[k], (y[k] == 2).astype(int))
    st = pd.read_feather(WF / "scores_raw8_xa.feather")
    st = st[st.fold_id == "f14"]
    diff = 0.0
    for i, p in enumerate(dz.pairs):
        d = pd.DatetimeIndex(F[p]["date"])
        s = st[st.pair == p]
        pos = d.get_indexer(pd.DatetimeIndex(pd.to_datetime(s.date, utc=True)))
        ok = pos >= 0
        if ok.any():
            diff = max(diff, float(np.max(np.abs(m.score(dz.X[p][pos[ok]]) - s.score.to_numpy(float)[ok]))))
    ppi, pti, _ = _rows_at(dz, ctl14.reset_index(drop=True))
    thr = float(np.median(m.score(dz.matrix(ppi, pti))))
    out = np.full(len(trades), np.nan)
    tpi, tti, tidx = _rows_at(dz, trades[["pair", "signal"]])
    out[tidx] = m.score(dz.matrix(tpi, tti))
    return out, thr, diff


def gap_at(rows: pd.DataFrame) -> np.ndarray:
    from research.xvenue.screen import DATA

    cb = DATA / "external" / "coinbase"

    def close(pid):
        t = pd.concat([pd.read_feather(cb / f"{pid}.feather"), pd.read_feather(cb / f"{pid}_ext.feather")])
        t = t.drop_duplicates("time").set_index("time").sort_index()
        return t.close.where(t.volume > 0)

    u = close("USDT-USD")
    u = u.reindex(pd.date_range(u.index.min(), u.index.max(), freq="15min")).ffill(limit=4)
    out = np.full(len(rows), np.nan)
    for p, g in rows.groupby("pair"):
        sym = p.split("/")[0]
        us = pd.read_feather(DATA / "binanceus" / f"{sym}_USDT-15m.feather")
        us = us.set_index(pd.DatetimeIndex(pd.to_datetime(us["date"], utc=True))).close
        c = close(f"{sym}-USD")
        idx = pd.DatetimeIndex(g.signal)
        out[g.index] = (np.log(c.reindex(idx) / u.reindex(idx)) - np.log(us.reindex(idx))).to_numpy(float)
    return out


def reweight(t: pd.DataFrame, w: np.ndarray) -> pd.Series:
    cs = t.stake_amount.astype(float).to_numpy()
    new = np.where(cs < 148.5, np.minimum(w * 150.0, cs), w * cs)
    return pd.Series(t.profit_abs.astype(float).to_numpy() * new / cs - new * 2 * 5 / 1e4, index=t.index), new


def main(plans=(FWD,), out: Path = OUT, expected: int | None = 48) -> int:
    """plans / out / expected: the monthly extension (forward_ext.py) reads fwd1..fwdN cumulatively"""
    from _burst_sizer import placebo_u
    from research.wfilter.scores import CONTROL, signal_bars

    t = _trades(plans)
    ctl_all = signal_bars(CONTROL)
    ctl14 = ctl_all[ctl_all.fold_id == "f14"][["pair", "signal"]]
    sa, thr_a, diff = range_hit(t, ctl14)
    sb = gap_at(t)
    gb14 = gap_at(ctl14.reset_index(drop=True))
    thr_b = float(np.nanmedian(gb14))
    fa = np.where(np.isnan(sa), np.nan, (sa >= thr_a).astype(float))
    fb = np.where(np.isnan(sb), np.nan, (sb >= thr_b).astype(float))
    wa = np.array([W.get(x, 1.0) for x in fa])
    wb = np.array([W.get(x, 1.0) for x in fb])
    inst = {"trades": int(len(t)), "refit_max_abs_diff": diff, "no_score_a": round(float(np.isnan(sa).mean()), 4),
            "no_score_b": round(float(np.isnan(sb).mean()), 4), "thr_a": thr_a, "thr_b_bp": round(thr_b * 1e4, 3),
            "thr_b_from": int(np.isfinite(gb14).sum())}
    inst["pass"] = bool(diff <= 1e-5 and inst["no_score_a"] <= 0.05 and inst["no_score_b"] <= 0.05 and (expected is None or len(t) == expected))
    doc = {"instrument": inst}
    if not inst["pass"]:
        doc["reading"] = "INSTRUMENT_FAILED"
        out.write_text(json.dumps(doc, indent=1) + "\n")
        print(json.dumps(doc, indent=1))
        return 1
    ctl = pd.Series(t.profit_abs.astype(float).to_numpy() - t.stake_amount.astype(float).to_numpy() * 2 * 5 / 1e4)
    arm, stake = reweight(t, wa * wb)
    only_a, _ = reweight(t, wa)
    only_b, _ = reweight(t, wb)
    day = pd.DatetimeIndex(pd.to_datetime(t.signal, utc=True).dt.floor("D"))
    ts = ((day - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy(np.int64)
    pl = []
    for seed in range(611, 621):
        u = np.array([placebo_u(p, np.array([s]), seed)[0] for p, s in zip(t.pair, ts)])
        pl.append(float(reweight(t, np.where(u < 0.5, 4 / 3, 2 / 3))[0].sum()))
    days = sorted(set(t.day))
    d = (arm - ctl).groupby(t.day).sum().reindex(days, fill_value=0.0).to_numpy()
    pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
    boot = d[pick].sum(axis=1)
    ci90 = [round(float(np.percentile(boot, q)), 2) for q in (5, 95)]
    diff_net = float(arm.sum() - ctl.sum())
    cell = pd.Series(np.char.add(np.where(fa == 1, "h", np.where(fa == 0, "l", "n")),
                                 np.where(fb == 1, "h", np.where(fb == 0, "l", "n"))))
    per = {c: {"n": int((cell == c).sum()), "ctl_net5_per_trade": round(float(ctl[cell == c].mean()), 3)
               if (cell == c).any() else None} for c in ("hh", "hl", "lh", "ll")}
    hh_ll = (per["hh"]["ctl_net5_per_trade"] - per["ll"]["ctl_net5_per_trade"]
             if per["hh"]["n"] and per["ll"]["n"] else None)
    if diff_net > 0 and arm.sum() > np.mean(pl):
        reading = "CONSISTENT"
    elif diff_net < 0 and ci90[1] < 0:
        reading = "INCONSISTENT"
    else:
        reading = "INCONCLUSIVE"
    doc.update({"reading": reading,
                "net5": {"control": round(float(ctl.sum()), 2), "combo": round(float(arm.sum()), 2),
                         "range_hit_only": round(float(only_a.sum()), 2), "gap_only": round(float(only_b.sum()), 2)},
                "combo_minus_control": round(diff_net, 2), "combo_minus_control_ci90": ci90,
                "placebo_net5": [round(x, 2) for x in pl], "placebo_mean": round(float(np.mean(pl)), 2),
                "rank_among_placebos": int(sum(x >= arm.sum() for x in pl)) + 1,
                "hi_share": {"a": round(float(np.nanmean(fa)), 3), "b": round(float(np.nanmean(fb)), 3)},
                "mean_stake_vs_ctl": round(float(stake.mean() / t.stake_amount.astype(float).mean()), 4),
                "cells": per, "hh_minus_ll_per_trade": None if hh_ll is None else round(hh_ll, 3),
                "in_sample_hh_minus_ll": {"early": 5.02, "late": 6.13}, "days": len(days),
                "window": [str(t.signal.min()), str(t.signal.max())]})
    out.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps(doc, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "NNNC")]
    sys.exit(main())
