"""Seed-N rate-cap inputs (seed 2: research/bear2022/fixes_s2_preregistration.json; seed 3: fixes_s3_...), after
mt2b / Y22B seed N are trained and before any seed-N arm runs. The rule is fix 1's, applied to each seed-N model's own
validation tail:

  wf   per fold: rate = MT2B_fNN_sN's share of validation-tail bars with p(trade) >= its loaded threshold, scored as
       research.nnmt2.pick_mt2t scored seed 1 (head-sizer two-pass, tails from research.hgb_sizer); the test-pass
       rows -> tables/wf_sN_fNN_model.parquet (the check's cap recomputation)
  y22  rate as research.bear2022.tevo.pick scored Y22B seed 1 (one pass over 2023-01-02..2026-09-07); the four 2022
       quarters' tables -> tables/2022_sN_fNN_model.parquet
  -> fix_rates.json "rates_sN" (keyed by MODEL_TRAIN_TIMERANGE). Also records each seed-N test table's max
     |p(trade)| difference from seed 1's (> 0: the seed-N weights were loaded).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear2022.rates_s2 [--reproduce-seed1] [--seed N] [--one]

  --seed N (default 2); --one: score one missing fold (or y22) and exit 3 while more remain (as rates_e12 --one).
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNMT")]
HERE = Path(__file__).resolve().parent
TAB = HERE / "tables"
RATES = HERE / "fix_rates.json"
SIG = STRAT / "research" / "nnnc_framework" / "signals"
FOLDS = STRAT / "evaluation" / "folds"
Y22 = ("2023-01-02", "2026-09-07")


def _save(rec: dict, seed: int = 2) -> None:
    allr = json.loads(RATES.read_text())
    allr[f"rates_s{seed}"] = rec
    allr[f"note_s{seed}"] = f"seed {seed}: research/bear2022/rates_s2.py, the same rule on each seed-{seed} model's own validation tail"
    RATES.write_text(json.dumps(allr, indent=1))


def _diff(new: pd.DataFrame, ref: pd.DataFrame) -> float:
    m = ref.assign(date=pd.to_datetime(ref["date"], utc=True))[["pair", "date", "p_trading_trade"]].merge(
        new[["pair", "date", "p_trading_trade"]], on=["pair", "date"], suffixes=("_s1", ""))
    return float(np.nanmax(np.abs(m["p_trading_trade"].to_numpy(float) - m["p_trading_trade_s1"].to_numpy(float))))


def wf_rate(fid: str, sfx: str = "_s2") -> tuple[float, float, int, pd.DataFrame]:
    from research.head_sizer import signals as HSS
    from research.indicator_screen import harvest as H
    from research.nnmt2.pick_mt2t import loaded_threshold, tail_rows

    HSS._no_transition()
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    fold, ts = HSS.tails(fid, pairs)
    cls = f"MT2B_{fid}{sfx}"
    t = HSS.two_pass(cls, "NNMT", fold, fold.train_start)
    thr = loaded_threshold(cls)
    tail = tail_rows(t, ts, fold)
    rate = float(np.mean(tail["p_trading_trade"].to_numpy(float) >= thr))
    return rate, thr, int(len(tail)), t[t["date"] >= fold.start].reset_index(drop=True)


def y22_rate(sfx: str = "_s2") -> tuple[float, float, int]:
    from research.head_sizer import signals as HSS
    from research.hgb_sizer import signals as HS
    from research.indicator_screen import harvest as H
    from research.indicator_screen import windows as W
    from research.nnmt2.pick_mt2t import loaded_threshold, tail_rows
    from research.nnnc_framework.signals import fold_table

    HSS._no_transition()
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    a, b = (pd.Timestamp(x, tz="UTC") for x in Y22)
    fold = W.Window("y22", "test", "late", b, b, a, b)  # as tevo.pick: the tail ends at the end of training
    t0 = HS.tail_starts(types.SimpleNamespace(pairs=pairs), fold, HS.raw_dates(pairs))
    ts = {pairs[k]: v for k, v in t0.items()}
    tab = fold_table(f"Y22B_f00{sfx}", f"{a:%Y%m%d}-{b:%Y%m%d}", "NNMT")
    tab["date"] = pd.to_datetime(tab["date"], utc=True)
    tail = tail_rows(tab, ts, fold)
    thr = loaded_threshold(f"Y22B_f00{sfx}")
    return float(np.mean(tail["p_trading_trade"].to_numpy(float) >= thr)), thr, int(len(tail))


def main(seed: int = 2, one: bool = False) -> int:
    from research.nnnc_framework.signals import fold_table

    TAB.mkdir(exist_ok=True)
    sfx = f"_s{seed}"
    rec = json.loads(RATES.read_text()).get(f"rates{sfx}", {})
    for f in json.loads((FOLDS / "plan_mt2b.json").read_text())["folds"]:
        fid, tr = f["fold_id"], f["train_timerange"]
        if tr in rec:
            continue
        rate, thr, n, test = wf_rate(fid, sfx)
        test.to_parquet(TAB / f"wf{sfx}_{fid}_model.parquet")
        rec[tr] = {"fold": fid, "rate": round(rate, 5), "threshold": thr, "tail_rows": n,
                   "test_max_diff_vs_seed1": round(_diff(test, pd.read_parquet(SIG / f"MT2B_{fid}.parquet")), 6)}
        print(json.dumps(rec[tr]), flush=True)
        _save(rec, seed)
        if one:
            return 3
    tr = "{}-{}".format(*(x.replace("-", "") for x in Y22))
    if tr not in rec:
        rate, thr, n = y22_rate(sfx)
        diffs = {}
        for q in json.loads((FOLDS / "plan_y22b.json").read_text())["folds"]:
            qt = fold_table(f"Y22B_f00{sfx}", q["test_timerange"], "NNMT")
            qt["date"] = pd.to_datetime(qt["date"], utc=True)
            qt.to_parquet(TAB / f"2022{sfx}_{q['fold_id']}_model.parquet")
            ref = TAB / f"2022_{q['fold_id']}_model.parquet"
            diffs[q["fold_id"]] = round(_diff(qt, pd.read_parquet(ref)), 6) if ref.is_file() else None
        rec[tr] = {"fold": "y22", "rate": round(rate, 5), "threshold": thr, "tail_rows": n,
                   "test_max_diff_vs_seed1": diffs}
        print(json.dumps(rec[tr]), flush=True)
        _save(rec, seed)
        if one:
            return 3
    bad = [r["fold"] for r in rec.values()
           if not all((v or 0) > 0 for v in (r["test_max_diff_vs_seed1"].values() if isinstance(r["test_max_diff_vs_seed1"], dict) else [r["test_max_diff_vs_seed1"]]))]
    print(f"seed-{seed} weights loaded everywhere" if not bad else f"*** SAME AS SEED 1: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--reproduce-seed1"]:  # instrument: the rule reproduces fix_rates.json "rates" on seed 1
        r = json.loads(RATES.read_text())["rates"]
        print("f00", round(wf_rate("f00", "")[0], 5), "committed", r["20210101-20230101"]["rate"])
        print("y22", round(y22_rate("")[0], 5), "committed", r["20230102-20260907"]["rate"])
        raise SystemExit(0)
    a = sys.argv[1:]
    raise SystemExit(main(int(a[a.index("--seed") + 1]) if "--seed" in a else 2, "--one" in a))
