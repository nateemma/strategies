"""Seed-ensemble rate-cap inputs (research/bear2022/fixes_e12_preregistration.json), before any e12 arm runs. The
averaged model's p(trade) = the mean of the seed-1 and seed-2 models' (as NNMT/_bear_fixes.py SeedEnsembleMixin);
fix 1's rule on its own validation tail:

  wf   per fold: both seeds scored as research.bear2022.rates_s2.wf_rate (head-sizer two-pass), averaged per
       (pair, date); rate = the tail's share of averaged p(trade) >= the loaded threshold (0.80, both seeds); the
       test rows -> tables/wf_e12_fNN_model.parquet
  y22  as rates_s2.y22_rate on the averaged Y22B_f00 / Y22B_f00_s2 tables; the 2022 quarters' averaged tables
       (tables/2022_fNN_model + 2022_s2_fNN_model) -> tables/2022_e12_fNN_model.parquet
  -> fix_rates.json "rates_e12". Instrument per fold: each seed's own tail rate reproduces its committed rate
     ("rates" / "rates_s2"), and each seed's test rows reproduce its committed test table (max |diff| ~ 0).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear2022.rates_e12 [--one]

  --one: score one missing fold (or y22) and exit 3 while more remain -- one process per fold, so memory cannot
  build up across folds (the all-in-one run was killed for memory on f14).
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
from research.bear2022.rates_s2 import FOLDS, RATES, SIG, TAB, Y22, _diff  # noqa: E402

COLS = ["pair", "date", "p_trading_trade"]


def _mean(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    m = a[COLS].merge(b[COLS], on=["pair", "date"], suffixes=("_1", "_2"), validate="one_to_one")
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError(f"seed tables cover different rows: {len(a)} / {len(b)} -> {len(m)}")
    return m.assign(p_trading_trade=(m["p_trading_trade_1"] + m["p_trading_trade_2"]) / 2)[COLS]


def _save(rec: dict) -> None:
    allr = json.loads(RATES.read_text())
    allr["rates_e12"] = rec
    allr["note_e12"] = "seed 1 + seed 2 averaged: research/bear2022/rates_e12.py, fix 1's rule on the averaged model's own tail"
    RATES.write_text(json.dumps(allr, indent=1))


def wf(fid: str, committed: dict) -> tuple[dict, pd.DataFrame]:
    from research.head_sizer import signals as HSS
    from research.indicator_screen import harvest as H
    from research.nnmt2.pick_mt2t import loaded_threshold, tail_rows

    HSS._no_transition()
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    fold, ts = HSS.tails(fid, pairs)
    tabs, thr, own, test_diff = [], set(), {}, {}
    for sfx, key, ref in (("", "rates", SIG / f"MT2B_{fid}.parquet"), ("_s2", "rates_s2", TAB / f"wf_s2_{fid}_model.parquet")):
        cls = f"MT2B_{fid}{sfx}"
        t = HSS.two_pass(cls, "NNMT", fold, fold.train_start)
        th = loaded_threshold(cls)
        thr.add(th)
        tail = tail_rows(t, ts, fold)
        own[key] = {"rate": round(float(np.mean(tail["p_trading_trade"].to_numpy(float) >= th)), 5),
                    "committed": committed[key]}
        test_diff[key] = round(_diff(t[t["date"] >= fold.start], pd.read_parquet(ref)), 6)
        tabs.append(t)
    if len(thr) != 1:
        raise ValueError(f"{fid}: the seeds load different thresholds {thr}")
    th = thr.pop()
    m = _mean(*tabs)
    tail = tail_rows(m, ts, fold)
    r = {"fold": fid, "rate": round(float(np.mean(tail["p_trading_trade"].to_numpy(float) >= th)), 5), "threshold": th,
         "tail_rows": int(len(tail)), "seed_rates_reproduced": own, "seed_test_max_diff_vs_committed": test_diff}
    return r, m[m["date"] >= fold.start].reset_index(drop=True)


def y22(committed: dict) -> dict:
    from research.hgb_sizer import signals as HS
    from research.indicator_screen import harvest as H
    from research.indicator_screen import windows as W
    from research.nnmt2.pick_mt2t import loaded_threshold, tail_rows
    from research.nnnc_framework.signals import fold_table

    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    a, b = (pd.Timestamp(x, tz="UTC") for x in Y22)
    fold = W.Window("y22", "test", "late", b, b, a, b)  # as rates_s2.y22_rate / tevo.pick
    t0 = HS.tail_starts(types.SimpleNamespace(pairs=pairs), fold, HS.raw_dates(pairs))
    ts = {pairs[k]: v for k, v in t0.items()}
    tabs, own, thr = [], {}, set()
    for sfx, key in (("", "rates"), ("_s2", "rates_s2")):
        t = fold_table(f"Y22B_f00{sfx}", f"{a:%Y%m%d}-{b:%Y%m%d}", "NNMT")
        t["date"] = pd.to_datetime(t["date"], utc=True)
        th = loaded_threshold(f"Y22B_f00{sfx}")
        thr.add(th)
        own[key] = {"rate": round(float(np.mean(tail_rows(t, ts, fold)["p_trading_trade"].to_numpy(float) >= th)), 5),
                    "committed": committed[key]}
        tabs.append(t)
    if len(thr) != 1:
        raise ValueError(f"y22: the seeds load different thresholds {thr}")
    th = thr.pop()
    tail = tail_rows(_mean(*tabs), ts, fold)
    for q in json.loads((FOLDS / "plan_y22b.json").read_text())["folds"]:
        qs = [pd.read_parquet(TAB / f"2022{s}_{q['fold_id']}_model.parquet") for s in ("", "_s2")]
        qs = [x.assign(date=pd.to_datetime(x["date"], utc=True)) for x in qs]
        _mean(*qs).to_parquet(TAB / f"2022_e12_{q['fold_id']}_model.parquet")
    return {"fold": "y22", "rate": round(float(np.mean(tail["p_trading_trade"].to_numpy(float) >= th)), 5),
            "threshold": th, "tail_rows": int(len(tail)), "seed_rates_reproduced": own}


def main(one: bool = False) -> int:
    allr = json.loads(RATES.read_text())
    rec = allr.get("rates_e12", {})
    for f in json.loads((FOLDS / "plan_mt2b.json").read_text())["folds"]:
        fid, tr = f["fold_id"], f["train_timerange"]
        if tr in rec:
            continue
        r, test = wf(fid, {k: allr[k][tr]["rate"] for k in ("rates", "rates_s2")})
        test.to_parquet(TAB / f"wf_e12_{fid}_model.parquet")
        rec[tr] = r
        print(json.dumps(r), flush=True)
        _save(rec)
        if one:
            return 3
    tr = "{}-{}".format(*(x.replace("-", "") for x in Y22))
    if tr not in rec:
        rec[tr] = y22({k: allr[k][tr]["rate"] for k in ("rates", "rates_s2")})
        print(json.dumps(rec[tr]), flush=True)
        _save(rec)
        if one:
            return 3
    bad = [r["fold"] for r in rec.values()
           if any(abs(v["rate"] - v["committed"]) > 1e-4 for v in r["seed_rates_reproduced"].values())
           or any(d > 1e-4 for d in r.get("seed_test_max_diff_vs_committed", {}).values())]
    print("seed rates and test tables reproduced everywhere" if not bad else f"*** NOT REPRODUCED: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(one=sys.argv[1:] == ["--one"]))
