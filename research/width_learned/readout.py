"""125 SC-002: the three width books with learned numbers beside the hand-set ones. Backtest results at 0.1 % a side on a fixed wallet, as recorded;
% a year = total profit / wallet / years. A description: nothing is chosen from it.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.width_learned.readout
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.cash_hurdle.cash import EARLY, add_floor
from research.width_learned.run import BOOKS, RUNS, jobs, plan

HERE = Path(__file__).resolve().parent


def main() -> int:
    val, n = {}, {}
    for mode in ("frozen", "learned"):
        for j in jobs(mode):
            x = json.loads((RUNS / mode / f"{j['book']}_{j['period']}_{j['fold']}_s{j['seed']}.json").read_text())
            era = ("early" if j["fold"] in EARLY else "late") if j["period"] == "wf" else j["period"]
            f = next(f for f in plan(j["book"], j["period"], j["seed"])["folds"] if f["fold_id"] == j["fold"])
            days = (pd.Timestamp(f["test_end"]) - pd.Timestamp(f["test_start"])).days
            v = val.setdefault((j["book"], mode, era, j["seed"]), [0.0, 0, 0])
            v[0] += x["wallet_pct"]
            v[1] += days
            v[2] += x["trades"]
    res = {}
    for b, (cls, _, ps) in BOOKS.items():
        res[b] = {"class": cls}
        for mode in ("frozen", "learned"):
            r = {}
            for era in ("early", "late", "y22", "f15"):
                s = {k[3]: v for k, v in val.items() if k[:3] == (b, mode, era)}
                if s:
                    per = {f"s{q}": round(v[0] * 365.25 / v[1] if era in ("early", "late") else v[0], 2) for q, v in s.items()}
                    r[era] = {"mean": round(float(np.mean(list(per.values()))), 2), **per, "trades": [v[2] for v in s.values()]}
            r["cash_floor"] = add_floor({e: r[e]["mean"] for e in ("early", "late")}, basis="backtest, 0.1 % a side")
            res[b][mode] = r
        js = [json.loads(f.read_text()) for f in sorted((RUNS / "learn").glob(f"{b}_*.json"))]
        n[b] = [{"run": "_".join((x["job"]["period"], x["job"]["fold"], f"s{x['job']['seed']}")),
                 **{k: [round(x[k], 4), round(x["frozen"][k], 4)] for k in ("cut", "threshold") if k in x and x["frozen"].get(k) is not None}} for x in js]
    res["numbers"] = n
    (HERE / "out" / "readout.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    for b in BOOKS:
        for mode in ("frozen", "learned"):
            print(b, mode, json.dumps(res[b][mode], default=float))
        for x in n[b]:
            print("   ", x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
