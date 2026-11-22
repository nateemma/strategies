"""068 third window verdict (preregistration_combo_y22.json + amendment 1): rs_combo_y22 vs w_free_y22_b150w and ten
offline day-block placebos on the 2022 quarters.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.wsizer.judge_combo_y22
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.wfilter.judge import ci, trades
from research.wsizer import judge_combo as J
from research.wsizer.build import HERE, STRAT
from research.wsizer.forward_combo import reweight

ARM, CONTROL = "rs_combo_y22", "w_free_y22_b150w"
TABLES = ("raw8_xa_y22", "cbgap_y22")
VERDICT = HERE / "verdict_combo_y22.json"


def _first_coinbase(pair: str) -> pd.Timestamp:
    from research.xvenue.screen import DATA

    t = pd.read_feather(DATA / "external" / "coinbase" / f"{pair.split('/')[0]}-USD.feather")
    return pd.Timestamp(t.time[t.volume > 0].min())


def main() -> int:
    from _burst_sizer import placebo_u

    arms = {ARM: trades(ARM), CONTROL: trades(CONTROL)}
    au = J.audit(arms, ARM, CONTROL, TABLES)
    t = J._flags(arms[ARM])
    first = {p: _first_coinbase(p) for p in t.pair.unique()}
    unlisted = t.signal < t.pair.map(first)
    au["b_unlisted_share"] = round(float(unlisted.mean()), 4)
    au["na_a_share"] = round(float((t.fa == "na").mean()), 4)
    au["na_b_listed_share"] = round(float(((t.fb == "na") & ~unlisted).mean()), 4)
    why = [w for w in J.refused(au) if not w.startswith("no-score share")]        # amendment 1 replaces this check
    for k in ("na_a_share", "na_b_listed_share"):
        if au[k] > 0.01:
            why.append(f"{k} {au[k]} > 0.01")
    c = arms[CONTROL].reset_index(drop=True)
    m = c.merge(t[["pair", "open_date", "fa", "fb", "cell", "net5"]].rename(columns={"net5": "arm_net5"}),
                on=["pair", "open_date"], how="left")
    w = m.fa.map(J.W).fillna(1.0).to_numpy() * m.fb.map(J.W).fillna(1.0).to_numpy()
    off_arm, _ = reweight(m, w)
    gap = abs(float(off_arm.sum()) - float(t.net5.sum()))
    au["offline_minus_backtest_net5"] = round(float(off_arm.sum()) - float(t.net5.sum()), 2)
    if gap > 0.10 * abs(float(c.net5.sum())):
        why.append(f"offline re-weighting misses the backtest by {gap:.1f} > 10% of |control net5|")
    doc = {"audit": au, "refused": why}
    if why:
        doc["verdict"] = "INSTRUMENT_FAILED"
    else:
        day = pd.DatetimeIndex(pd.to_datetime(m.signal, utc=True).dt.floor("D"))
        ts = ((day - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy(np.int64)
        pls = [reweight(m, np.where(np.array([placebo_u(p, np.array([s]), seed)[0] for p, s in zip(m.pair, ts)]) < 0.5,
                                    4 / 3, 2 / 3))[0] for seed in range(611, 621)]
        days = sorted(set(t.day) | set(c.day))
        dd = lambda s, d: s.groupby(d).sum().reindex(days, fill_value=0.0).to_numpy()  # noqa: E731
        da, dc = dd(t.net5, t.day), dd(c.net5, c.day)
        dp = np.mean([dd(p, c.day) for p in pls], axis=0)
        pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
        net = {"control": round(float(c.net5.sum()), 2), "combo": round(float(t.net5.sum()), 2)}
        years = 365 / 365.25
        res = {"net5": net, "pct_per_year_vs_ctl": round(100 * (net["combo"] - net["control"]) / 2500 / years, 2),
               "minus_placebo_mean": round(float((da - dp).sum()), 2),
               "minus_placebo_mean_ci": ci((da - dp)[pick].sum(axis=1)),
               "minus_control_ci": ci((da - dc)[pick].sum(axis=1)),
               "placebo_net5": [round(float(p.sum()), 2) for p in pls],
               "rank_among_placebos": int(sum(float(p.sum()) >= net["combo"] for p in pls)) + 1,
               "range_hit_only": round(float(reweight(m, m.fa.map(J.W).fillna(1.0).to_numpy())[0].sum()), 2),
               "gap_only": round(float(reweight(m, m.fb.map(J.W).fillna(1.0).to_numpy())[0].sum()), 2),
               "cells_ctl_net5_per_trade": {k: {"n": int((m.cell == k).sum()), "net5": round(float(m.net5[m.cell == k].mean()), 3)}
                                            for k in ("hh", "hl", "lh", "ll")},
               "per_quarter_net5": {f: {"control": round(float(c.net5[c.fold_id == f].sum()), 2),
                                        "combo": round(float(t.net5[t.fold_id == f].sum()), 2)} for f in sorted(set(c.fold_id))}}
        res["conditions"] = {"a_beats_control": net["combo"] > net["control"], "b_ci_vs_placebo": res["minus_placebo_mean_ci"][0] > 0}
        doc[ARM] = res
        doc["verdict"] = "PASS" if all(res["conditions"].values()) else "FAIL"
    VERDICT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps({k: doc[k] for k in ("verdict", "refused")}), json.dumps(doc.get(ARM, {}).get("conditions")))
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "NNNC")]
    sys.exit(main())
