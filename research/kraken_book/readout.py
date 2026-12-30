"""124 SC-002: the book with the numbers it learns in training, beside the recorded one with the hand-set numbers. Study 104's readout
(Kraken's tiered fees, maker and taker legs, spread, fixed 10k wallet). A description: nothing is chosen from it.

    PYTHONPATH=.:evaluation:NNNC:utils:LongShort ../../.venv/bin/python -W ignore -m research.kraken_book.readout
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.kraken_book.run import PLANS, RUNS, plan
from research.kraken_mx import mx

HERE = Path(__file__).resolve().parent


def trades(name: str, period: str, seed: int) -> tuple[pd.DataFrame, dict]:
    """the table and the maker-exit events in the form mx.net and mx._xm expect"""
    rows, ev = [], {}
    for f in plan(period, seed)["folds"]:
        stem = f"{period}_{f['fold_id']}_s{seed}"
        d = pd.read_feather(RUNS / name / f"{stem}.feather")
        d["fold_id"] = f["fold_id"]
        d["entry_fill_ms"] = [next(o for o in json.loads(x) if o.get("ft_is_entry"))["order_filled_timestamp"] for x in d.orders]
        rows.append(d)
        for x in map(json.loads, (RUNS / name / f"{stem}.events.jsonl").read_text().splitlines()):
            ev.setdefault((x["pair"], x["open"]), []).append(x)
    t = pd.concat(rows, ignore_index=True)
    for c in ("open_date", "close_date"):
        t[c] = pd.to_datetime(t[c], utc=True).astype("datetime64[ns, UTC]")
    t["era"] = np.where(t.fold_id.isin(mx.mk.EARLY), "early", "late")
    om = t.open_date.map(lambda x: int(x.timestamp() * 1000))
    t["entry_first_bar"] = (t.entry_fill_ms - om >= 0) & (t.entry_fill_ms - om < mx.M1.BAR_MS)
    return t, ev


def main() -> int:
    from research.cash_hurdle.cash import add_floor

    rd, res = {"wf": mx._pct, "y22": mx._y22, "f15": mx._f15}, {"seeds": {}}
    rec = json.loads((HERE.parent / "vol_tilt" / "out" / "verdict.json").read_text())
    for s in (1, 2):
        r = {}
        for p in PLANS:
            t, ev = trades("learned", p, s)
            r[p] = rd[p](mx.net(t, mx._xm(t, ev))) | {"trades": len(t)}
        res["seeds"][f"s{s}"] = {"learned": r, "recorded": {p: rec["seeds"][f"s{s}"]["VT"][p] for p in PLANS}}
    for who in ("learned", "recorded"):
        m = lambda p, k: round(float(np.mean([v[who][p][k] for v in res["seeds"].values()])), 2)  # noqa: E731
        res[who] = {"early": m("wf", "early"), "late": m("wf", "late"), "y2022": m("y22", "y2022"), "dd2022": m("y22", "chained_dd"), "f15_total": m("f15", "total_pct")}
        res[who]["cash_floor"] = add_floor({k: res[who][k] for k in ("early", "late")}, basis="")
    js = [json.loads(f.read_text()) for f in sorted((RUNS / "learn").glob("wf_*.json"))]
    res["numbers"] = [{"run": f"{x['job']['fold']}_s{x['job']['seed']}", **{k: [round(x[k], 4), round(x["frozen"][k], 4)] for k in ("cut", "threshold")}} for x in js]
    (HERE / "out" / "readout.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: res[k] for k in ("learned", "recorded")}, default=float))
    for s, v in res["seeds"].items():
        print(s, json.dumps(v["learned"], default=float))
    for x in res["numbers"]:
        print(x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
