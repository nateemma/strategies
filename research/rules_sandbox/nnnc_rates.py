"""NNNC rate cap inputs (nnnc_first_uses.json): each model's share of validation-tail bars at or above its threshold.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.rules_sandbox.nnnc_rates

Writes sections of research/bear2022/fix_rates.json, keyed by MODEL_TRAIN_TIMERANGE:
  rates_aro, rates_aro_s2         wf_aro_g24's entry threshold. BaseNNStrategy's prediction_threshold rounds to 2 decimals,
                                  so entries fire at round(threshold, 2); each table's entries are checked against it.
  rates_cs_aro, rates_cs_aro_s2   the cs_aro books' agree threshold (WidthSizerMixin keeps 4 decimals).
  rates_y22aro                    Y22ARO's one model, from y22aro_tail.parquet (research.rules_sandbox.nnnc_rates --y22-tail).
The tails end before each fold's test window. Nothing here reads test rows except the check on entries.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.rules_sandbox import books as B
from research.rules_sandbox import cache as C
from research.rules_sandbox import manifest as M

STRAT = M.STRAT
RATES = STRAT / "research" / "bear2022" / "fix_rates.json"
Y22_TAIL = M.TABLES / "Y22ARO_s1_tail.parquet"
Y22_RANGE = ("2023-01-02", "2026-09-07")


def entry_threshold(fold: str, seed: int) -> float:
    """The threshold the fold's table entered at: its class's .json, rounded as the parameter rounds it."""
    sfx = "" if seed == 1 else f"_s{seed}"
    d = json.loads((STRAT / "NNNC" / f"NNNC_ARO_{fold}{sfx}.json").read_text())
    return round(float(d["params"]["buy"]["prediction_threshold"]), 2)


def rate_at(tail: pd.DataFrame, threshold: float) -> float:
    return float(np.mean(tail["p_buy"].to_numpy(float) >= threshold))


def build() -> dict:
    allr = json.loads(RATES.read_text())
    plan = json.loads((C.FOLDS / "plan_wf_aro_g24.json").read_text())
    for seed in (1, 2):
        wf, cs = {}, {}
        book = B.load("cs_aro" if seed == 1 else "cs_aro_s2")
        for f in plan["folds"]:
            fid, tr = f["fold_id"], f["train_timerange"]
            tail = C.load_table("ARO", fid, seed, "tail")
            if tail["date"].max() >= pd.Timestamp(f["test_start"], tz="UTC"):
                raise SystemExit(f"{fid} seed {seed}: tail reaches the test window")
            test = C.load_table("ARO", fid, seed)
            thr = entry_threshold(fid, seed)
            floor = float(test.loc[test["enter_long"] == 1, "p_buy"].min())
            if floor < thr:
                raise SystemExit(f"{fid} seed {seed}: an entry at p_buy {floor} is below the threshold {thr}")
            wf[tr] = {"fold": fid, "rate": round(rate_at(tail, thr), 5), "threshold": thr, "tail_rows": len(tail)}
            athr = float(book["folds"][fid]["threshold"])
            cs[tr] = {"fold": fid, "rate": round(rate_at(tail, athr), 5), "threshold": athr, "tail_rows": len(tail)}
        sfx = "" if seed == 1 else f"_s{seed}"
        allr[f"rates_aro{sfx}"], allr[f"rates_cs_aro{sfx}"] = wf, cs
    if Y22_TAIL.is_file():
        tail = pd.read_parquet(Y22_TAIL)
        d = json.loads((STRAT / "NNNC" / "Y22ARO_f00.json").read_text())
        thr = round(float(d["params"]["buy"]["prediction_threshold"]), 2)
        tr = "{}-{}".format(*(x.replace("-", "") for x in Y22_RANGE))
        allr["rates_y22aro"] = {tr: {"fold": "y22", "rate": round(rate_at(tail, thr), 5), "threshold": thr, "tail_rows": len(tail)}}
    allr["note_aro"] = "NNNC: research/rules_sandbox/nnnc_rates.py, the same rule on each ARO model's own validation tail"
    RATES.write_text(json.dumps(allr, indent=1))
    return allr


def y22_tail() -> int:
    """Y22ARO's validation tail, as research.bear2022.rates_s2.y22_rate reads Y22B's (one pass over its training window)."""
    import types

    from research.head_sizer import signals as HSS
    from research.hgb_sizer import signals as HS
    from research.indicator_screen import harvest as H
    from research.indicator_screen import windows as W
    from research.nnmt2.pick_mt2t import tail_rows
    from research.nnnc_framework.signals import fold_table

    HSS._no_transition()
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    a, b = (pd.Timestamp(x, tz="UTC") for x in Y22_RANGE)
    fold = W.Window("y22", "test", "late", b, b, a, b)
    t0 = HS.tail_starts(types.SimpleNamespace(pairs=pairs), fold, HS.raw_dates(pairs))
    ts = {pairs[k]: v for k, v in t0.items()}
    tab = fold_table("Y22ARO_f00", f"{a:%Y%m%d}-{b:%Y%m%d}", "NNNC")
    tab["date"] = pd.to_datetime(tab["date"], utc=True)
    tail_rows(tab, ts, fold).reset_index(drop=True).to_parquet(Y22_TAIL)
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--y22-tail"]:
        raise SystemExit(y22_tail())
    r = build()
    for sec in ("rates_aro", "rates_aro_s2", "rates_cs_aro", "rates_cs_aro_s2", "rates_y22aro"):
        print(sec, [v["rate"] for v in r.get(sec, {}).values()])
