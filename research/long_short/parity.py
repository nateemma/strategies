"""122 SC-010: the class's long side with our frozen numbers, on the research book's own candles, against that book's recorded trades.

    PYTHONPATH=.:evaluation:NNNC:utils:LongShort ../../.venv/bin/python -m research.long_short.parity [period ...]
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

from research.long_short import lists as L
from research.long_short.run import ROOT, RUNS, STRAT


def recorded(period: str, seed: int, book: str = "gl_he2s25") -> pd.DataFrame:
    g, f = L.periods()[period][3], period.removeprefix("y22_")
    z = json.loads(next((STRAT / "regime" / "arms").glob(f"{book}_{g}_{seed}_{f}_*.json")).read_text())["result_file"]
    with zipfile.ZipFile(ROOT / "user_data" / "backtest_results" / z) as x:
        n = next(n for n in x.namelist() if n.endswith(".json") and "config" not in n and "_LS" not in n and n.startswith(z[:-4]) and n == f"{z[:-4]}.json")
        d = pd.DataFrame(next(iter(json.loads(x.read(n))["strategy"].values()))["trades"])
    d["open_date"], d["close_date"] = pd.to_datetime(d.open_date, utc=True), pd.to_datetime(d.close_date, utc=True)
    return d


def compare(period: str, seed: int, name: str = "par_he2s25") -> tuple[dict, pd.DataFrame]:
    a = pd.read_feather(RUNS / name / f"{period}_s{seed}_c0.feather")
    b = recorded(period, seed)
    b = b[b.open_date < pd.Timestamp(L.periods()[period][1], tz="UTC")]        # f15 was recorded to 2026-12-06; this study's data ends on 11-25
    a["coin"], b["coin"] = a.pair.str.split("/").str[0], b.pair.str.split("/").str[0]
    m = a.merge(b, on=["coin", "open_date"], how="outer", suffixes=("", "_r"), indicator=True)
    x = m[m._merge == "both"]
    r = {"mine": len(a), "recorded": len(b), "same_entry": len(x), "same_exit_time_and_reason": int(((x.close_date == x.close_date_r) & (x.exit_reason == x.exit_reason_r)).sum()),
         "same_price": int(((x.open_rate / x.open_rate_r - 1).abs() < 1e-5).sum()), "same_stake": int(((x.stake_amount / x.stake_amount_r - 1).abs() < .005).sum()),
         "profit_mine": round(float(a.profit_abs.sum()), 1), "profit_recorded": round(float(b.profit_abs.sum()), 1)}
    return r, m


if __name__ == "__main__":
    ps = sys.argv[1:] or list(L.periods())
    out = {f"{p}_s{s}": compare(p, s)[0] for p in ps for s in (1, 2) if (RUNS / "par_he2s25" / f"{p}_s{s}_c0.feather").is_file()}
    t = {k: sum(v[k] for v in out.values()) for k in next(iter(out.values()))}
    res = {"total": t, "share_same_entry": round(t["same_entry"] / max(t["recorded"], t["mine"]), 4), "share_same_exit": round(t["same_exit_time_and_reason"] / t["same_entry"], 4),
           "share_same_stake": round(t["same_stake"] / t["same_entry"], 4), "runs": out}
    (Path(__file__).parent / "out" / "parity.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["total"]), {k: v for k, v in res.items() if k.startswith("share")})
