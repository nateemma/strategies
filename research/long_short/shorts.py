"""122 SC-001 (gate): the short-only backtests of the class against 117's replay on the same lists, four clock hours.

    PYTHONPATH=.:evaluation:NNNC:utils:LongShort ../../.venv/bin/python -m research.long_short.shorts
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from research.long_short import lists as L
from research.long_short.run import RUNS

WHY = {"roi": 0, "stop_loss": 1, "short_time": 2}


def price(d: pd.DataFrame) -> pd.Series:
    """a short's profit in dollars at 118's costs: 0.05 % taker a side, 3 bp slippage, 10 bp more on stops, funding as paid"""
    k = d.close_rate / d.open_rate
    slip = .0003 + .001 * (d.exit_reason == "stop_loss")
    return d.stake_amount * ((1 - k) - .0005 * (1 + k) - .0003 - slip * k) + d.funding_fees


def main() -> int:
    out, rows = {}, []
    for c in L.su.CLOCKS:
        r = L.replay(c)
        r["open_date"] = pd.to_datetime(r.open, utc=True)
        r["why"] = r.why.replace(3, 2)                 # both end with the period or the coin
        for p in L.periods():
            d = pd.read_feather(RUNS / "shorts" / f"{p}_s1_c{c}.feather")
            d["coin"] = d.pair.str.split("/").str[0]
            m = d.merge(r[r.period == p], on=["coin", "open_date"], how="outer", indicator=True)
            m["clock"], m["period"] = c, p
            rows.append(m)
    m = pd.concat(rows, ignore_index=True)
    both = m[m._merge == "both"].copy()
    ends = both.exit_reason == "force_exit"
    both["usd"], both["usd_r"] = price(both), 300 * both.y
    n = int((m._merge != "right_only").sum())
    for era, g in both.groupby("era"):
        y = L.su.ERA[era][2]
        a, b = g.usd.sum() / 100 / 4 / y, g.usd_r.sum() / 100 / 4 / y
        cut = g[g.exit_reason == "force_exit"]
        e = (cut.usd - cut.usd_r).sum() / 100 / 4 / y
        out[era] = {"backtest_pct_yr": round(a, 2), "replay_pct_yr": round(b, 2), "difference": round(a - b, 2), "of_which_cut_at_period_end": round(e, 2), "trades": len(g)}
    res = {"backtest_shorts": n, "replay_shorts": int((m._merge != "left_only").sum()), "same_coin_and_time": len(both),
           "share_same_entry": round(len(both) / len(m), 4), "share_same_exit_reason": round(float((both.exit_reason[~ends].map(WHY) == both.why[~ends]).mean()), 4),
           "cut_at_period_end": int(ends.sum()), "eras": out}
    res["gate_pass"] = res["share_same_entry"] >= .99 and res["share_same_exit_reason"] >= .95 and all(abs(v["difference"] - v["of_which_cut_at_period_end"]) <= 1 for v in out.values())
    (Path(__file__).parent / "out" / "sc001.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0 if res["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
