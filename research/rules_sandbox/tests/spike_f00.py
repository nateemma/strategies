"""Feasibility spike (042 research R9, T004): replay f00 of w_aro and mt2b, compare with the records. Not a test.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.rules_sandbox.tests.spike_f00 [--folds f00,f05] [--tags w_aro,mt2b]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.clfstudy.data import load_pair
from research.exit_coupling import feasibility as F
from research.rules_sandbox import replay as R

STRAT = Path(__file__).resolve().parents[3]
SIG = STRAT / "research" / "nnnc_framework" / "signals"
BOOKS = {
    "w_aro": ("ARO", "width", "NNNC_W_ARO"),
    "mt2b": ("MT2B", "recorded", "NNMT2_LR_RI_TBA_BT"),
    "wf_aro_g24": ("ARO", "recorded", "NNNC_A_Raw_Open"),
}


def width_cuts(cls_name):
    from evaluation.fingerprint import load_strategy_class

    return load_strategy_class(cls_name).WIDTH_CUTS


def run(tag: str, fold: str) -> dict:
    src, kind, cls_name = BOOKS[tag]
    plan = json.loads((STRAT / "evaluation/folds" / f"plan_{tag}.json").read_text())
    f = next(x for x in plan["folds"] if x["fold_id"] == fold)
    rec = json.loads((STRAT / "regime/arms" / f"{tag}_{fold}_{fold.upper()}.json").read_text())
    res = rec["framework_resolved"]
    from evaluation.fingerprint import load_strategy_class
    from utils.FamilyExits import class_level_exit_params

    cls = load_strategy_class(cls_name)
    params = class_level_exit_params(cls, res["sell"])
    over = {"stoploss_grace_hours": float(res["sell"].get("stoploss_grace_hours", 0.0)),
            "stoploss_grace_level": float(res["sell"].get("stoploss_grace_level", 0.0))}
    hold = getattr(cls, "HOLD_WINDOW_HOURS", None)
    if hold is not None:
        over["unclog_12h_hours"] = max(params.unclog_12h_hours, float(hold))
    params = dataclasses.replace(params, **over)
    fam = next(iter(rec.get("family_trade_counts") or {}), None)
    params = F.family_params(cls, params, fam) if fam else params
    roi_map = res["attributes"].get("minimal_roi") or {}
    roi = float(roi_map["0"]) if "0" in roi_map else None
    params, rules = R.with_take_profit_rules(params, None)
    t = pd.read_parquet(SIG / f"{src}_{fold}.parquet")
    t["date"] = pd.to_datetime(t["date"], utc=True)
    if kind == "width":
        cut = width_cuts(cls_name)[f["train_timerange"]]
        buy = res["buy"]
        m = (t["guard_metric"] < 0.3) & (t["bb_width"] > 0.035) & (t["bb_width"] >= cut)
        m &= (t["volume"] > 0) & (t["rvol"] > float(buy.get("entry_rvol_threshold", -1)))
    else:
        m = t["enter_long"] == 1
    from research.indicator_screen import harvest as H
    whitelist = list(H.base_config()["exchange"]["pair_whitelist"])
    pairs, starts, ends = {}, {}, {}
    a, z = pd.Timestamp(f["test_start"], tz="UTC"), pd.Timestamp(f["test_end"], tz="UTC")
    for p in whitelist:
        if p not in set(t["pair"]):
            continue
        b, dates = F.bars_for(p)
        vol = load_pair(p)["volume"].to_numpy(float)
        g = t.loc[m & (t["pair"] == p), "date"]
        idx = dates.get_indexer(pd.DatetimeIndex(g))
        pairs[p] = R.PairInput(b, vol, dates.tz_localize(None).to_numpy("datetime64[ns]"), np.sort(idx[idx >= 0]))
        starts[p] = int(dates.searchsorted(a))
        ends[p] = int(dates.searchsorted(z)) - 1
    out = R.run(pairs, whitelist, starts, ends, params, roi, rules=rules)
    from evaluation.bootstrap import _trades
    import evaluation.pool  # noqa: F401  (pins bootstrap.BT_RESULTS)

    rows = _trades(rec)
    rk = {(x["pair"], pd.Timestamp(x["open_date"]).tz_convert("UTC"), pd.Timestamp(x["close_date"]).tz_convert("UTC")): x
          for x in rows}
    sk = {(x.pair, pd.Timestamp(x.open_date, tz="UTC"), pd.Timestamp(x.close_date, tz="UTC")): x for x in out.trades}
    both = set(rk) & set(sk)
    ko = {k[:2] for k in rk} & {k[:2] for k in sk}
    stake_diff = [abs(rk[k]["stake_amount"] - sk[k].stake) for k in both]
    return {"tag": tag, "fold": fold, "recorded": len(rk), "sandbox": len(sk), "entry_match": len(ko) / max(len(rk | sk), 1),
            "trade_match": len(both) / max(len(rk | sk), 1), "wallet_rec": rec["wallet_profit_pct"],
            "wallet_sbx": round(out.wallet_profit_pct or 0.0, 3), "stake_diff_max": round(max(stake_diff, default=0), 3),
            "counts": out.counts, "rec_only": sorted(str(k) for k in set(rk) - set(sk))[:4],
            "sbx_only": sorted(str(k) for k in set(sk) - set(rk))[:4]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="f00")
    ap.add_argument("--tags", default="w_aro,mt2b")
    a = ap.parse_args()
    for tag in a.tags.split(","):
        for fold in a.folds.split(","):
            print(json.dumps(run(tag, fold), default=str), flush=True)
