"""Head sizer study: per-fold score tables for cs_prof and cs_flmix (<arm>/preregistration.json).

Two forward passes per fold (tail, then test window alone) through the heads-trained NNMT (MT_LR_RI_AH_fNN) and, for the flow mix, ARO
(NNNC_CS_ARO_fNN), (fold_table; strict
model keys, never trains). Their test-window rows must equal the committed signal tables (max |diff|
<= 1e-6). Written in the HGB sizer's layout so its strategy, pick and instrument read them unchanged:

  user_data/data/head_sizer_<arm>/HGB_fNN.parquet   date, pair, p_buy (= the arm's score), every bar
  user_data/data/head_sizer_<arm>/HGB_fNN.json      meta (fit_last empty: nothing is fitted on labels)
  user_data/data/head_sizer_<arm>/signals_fNN.parquet  the ARO_fNN test table with p_buy replaced

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.head_sizer.signals --arm prof|flmix|nnmt2|nnmt2a|nnmt2b|nnmt2d|nnmt2e --fold f00
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]

HERE = Path(__file__).resolve().parent
SIG = STRAT / "research" / "nnnc_framework" / "signals"
DATA = STRAT.parents[1] / "user_data" / "data"
TOL = 1e-6


def out_dir(arm: str) -> Path:
    return DATA / f"head_sizer_{arm}"


def _utc(s) -> pd.Series:
    d = pd.to_datetime(s)
    return d.dt.tz_localize("UTC") if d.dt.tz is None else d.dt.tz_convert("UTC")


def tails(fid: str, pairs: list[str]) -> tuple[object, dict]:
    from research.hgb_sizer import signals as HS
    from research.indicator_screen import windows as W

    fold = next(f for f in W.folds() if f.id == fid)
    panel = types.SimpleNamespace(pairs=pairs)
    t = HS.tail_starts(panel, fold, HS.raw_dates(pairs))
    return fold, {pairs[k]: v for k, v in t.items()}


def _check(new: pd.DataFrame, ref: pd.DataFrame, cols: list[str], what: str) -> float:
    m = ref.assign(date=_utc(ref["date"]))[["pair", "date", *cols]].merge(
        new[["pair", "date", *cols]], on=["pair", "date"], how="left", suffixes=("_ref", ""))
    diff = max(float(np.nanmax(np.abs(m[c].to_numpy(float) - m[f"{c}_ref"].to_numpy(float)))) for c in cols)
    miss = int(m[cols[0]].isna().sum() - m[f"{cols[0]}_ref"].isna().sum())
    if not diff <= TOL or miss > 0:
        raise SystemExit(f"INCONCLUSIVE: {what} test rows differ from the committed table (max |diff| {diff:.2e}, "
                         f"missing {miss})")
    return diff


def ecdf(fit: np.ndarray):
    xs = np.sort(fit[np.isfinite(fit)])
    return lambda x: np.searchsorted(xs, x, side="right") / len(xs)


def _no_transition() -> None:
    """The transition stand-in (post-model, MODEL_KEY_IGNORED) needs a DataProvider for BTC that fold_table's
    offline context lacks; switch it off on the loaded instance. Head / ARO probabilities do not depend on it,
    and _check verifies them against the committed tables."""
    import pick_threshold as PT

    if getattr(PT._load_fold_context, "_head_sizer", False):
        return
    orig = PT._load_fold_context

    def wrapped(*a, **k):
        strat, cfg = orig(*a, **k)
        strat.TR_UP_CELL = strat.TR_DOWN_CELL = None
        return strat, cfg

    wrapped._head_sizer = True
    PT._load_fold_context = wrapped


def two_pass(cls: str, family: str, fold, start: pd.Timestamp) -> pd.DataFrame:
    """Tail rows from a pass over [start, test start); test rows from a pass over the test window alone, as
    the backtest loads it (test window + startup candles). One pass over both differs on the test rows: the
    indicators' warm-up depends on how much history is loaded (f00: up to 0.09 on p_profit_neutral)."""
    from research.nnnc_framework.signals import fold_table

    parts = []
    for a, b, last in ((start, fold.start, False), (fold.start, fold.end, True)):
        t = fold_table(cls, f"{a:%Y%m%d}-{b:%Y%m%d}", family)
        t["date"] = _utc(t["date"])
        # the committed test tables include the end bar (freqtrade's inclusive timerange end)
        parts.append(t[(t["date"] >= a) & ((t["date"] <= b) if last else (t["date"] < b))])
    return pd.concat(parts, ignore_index=True)


def run(arm: str, fid: str) -> dict:
    from research.indicator_screen import harvest as H

    _no_transition()
    aro_ref = pd.read_parquet(SIG / f"ARO_{fid}.parquet")
    # the config's pairs, not the test table's: XRP has no candles 2021-01 -> 2023-07, so it is absent from the
    # f00-f02 test tables but has a validation tail (in 2021-01) where the pick reads its width-book run starts
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    fold, ts = tails(fid, pairs)
    # the tail pass loads the whole training window, as the strategy's own pick frames (and cs_aro's pick) do:
    # a pair whose candles resume inside the tail (XRP 2023-07) is then gap-filled and warmed up the same way
    start = fold.train_start
    info = {"fold": fid, "tail_pass_start": str(start), "tail_starts": {p: str(v) for p, v in ts.items()}}
    if arm == "nnmt2":  # 041: the stacked signal head of NNMT2_LR_RI (plan_mt2)
        m2 = two_pass(f"MT2_{fid}", "NNMT", fold, start)
        info["mt2_test_max_diff"] = _check(m2, pd.read_parquet(SIG / f"MT2_{fid}.parquet"), ["p_signal_buy"], "MT2")
        tab = m2[["date", "pair"]].assign(p_buy=m2["p_signal_buy"].to_numpy(float))
        return _write(arm, fid, tab, aro_ref, info)
    if arm in ("nnmt2a", "nnmt2b"):  # 041 follow-ups: the ATR-barrier signal head (plan_mt2a / plan_mt2b, the latter
        # with the binary trading head as an input); direction readout (research/tb_model)
        mdl = {"nnmt2a": "MT2A", "nnmt2b": "MT2B"}[arm]
        m2 = two_pass(f"{mdl}_{fid}", "NNMT", fold, start)
        info[f"{mdl.lower()}_test_max_diff"] = _check(m2, pd.read_parquet(SIG / f"{mdl}_{fid}.parquet"),
                                                      ["p_signal_buy", "p_signal_sell"], mdl)
        d = m2["p_signal_buy"].to_numpy(float) - m2["p_signal_sell"].to_numpy(float)
        tab = m2[["date", "pair"]].assign(p_buy=0.5 * (d + 1.0))
        return _write(arm, fid, tab, aro_ref, info)
    if arm in ("nnmt2d", "nnmt2e"):  # 041 follow-ups: the direction-only signal head (plan_mt2d; plan_mt2e without
        # the trading input); score = p(up)
        mdl = {"nnmt2d": "MT2D", "nnmt2e": "MT2E"}[arm]
        m2 = two_pass(f"{mdl}_{fid}", "NNMT", fold, start)
        info[f"{mdl.lower()}_test_max_diff"] = _check(m2, pd.read_parquet(SIG / f"{mdl}_{fid}.parquet"), ["p_signal_up"], mdl)
        tab = m2[["date", "pair"]].assign(p_buy=m2["p_signal_up"].to_numpy(float))
        return _write(arm, fid, tab, aro_ref, info)
    ah = two_pass(f"MT_LR_RI_AH_{fid}", "NNMT", fold, start)
    info["ah_test_max_diff"] = _check(ah, pd.read_parquet(SIG / f"MT_LR_RI_AH_{fid}.parquet"),
                                      ["p_profit_neutral", "p_flow_neutral"], "MT_LR_RI_AH")
    if arm == "prof":
        tab = ah[["date", "pair"]].assign(p_buy=1.0 - ah["p_profit_neutral"].to_numpy(float))
    else:
        aro = two_pass(f"NNNC_CS_ARO_{fid}", "NNNC", fold, start)
        info["aro_test_max_diff"] = _check(aro, aro_ref, ["p_buy"], "ARO")
        m = ah[["date", "pair", "p_flow_neutral", "volume"]].merge(
            aro[["date", "pair", "p_buy"]], on=["date", "pair"], how="inner")
        fit = ((m["date"] >= m["pair"].map(ts)) & (m["date"] < fold.start) & (m["volume"] > 0)).to_numpy()
        flow = 1.0 - m["p_flow_neutral"].to_numpy(float)
        aro_p = m["p_buy"].to_numpy(float)
        fa, ff = ecdf(aro_p[fit]), ecdf(flow[fit])
        tab = m[["date", "pair"]].assign(p_buy=0.5 * fa(aro_p) + 0.5 * ff(flow))
        info["ecdf_fit_rows"] = int(fit.sum())
    return _write(arm, fid, tab, aro_ref, info)


def _write(arm: str, fid: str, tab: pd.DataFrame, aro_ref: pd.DataFrame, info: dict) -> dict:
    tab = tab.dropna(subset=["p_buy"]).reset_index(drop=True)
    out = out_dir(arm)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_parquet(out / f"HGB_{fid}.parquet", index=False)
    sig = aro_ref.assign(date=_utc(aro_ref["date"])).drop(columns="p_buy").merge(tab, on=["date", "pair"], how="left")
    sig.to_parquet(out / f"signals_{fid}.parquet", index=False)
    info |= {"rows": len(tab), "fit_last": {},
             "sha256": hashlib.sha256((out / f"HGB_{fid}.parquet").read_bytes()).hexdigest()}
    (out / f"HGB_{fid}.json").write_text(json.dumps(info, indent=1, default=str))
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["prof", "flmix", "nnmt2", "nnmt2a", "nnmt2b", "nnmt2d", "nnmt2e"])
    ap.add_argument("--fold", required=True)
    a = ap.parse_args(argv)
    r = run(a.arm, a.fold)
    print(json.dumps({k: v for k, v in r.items() if k != "tail_starts"}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
