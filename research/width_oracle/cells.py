"""044 T017: one cell per arm x era -- trades, net P&L (5/15 bp), per-trade, drawdown, pp, realised skill.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.width_oracle.cells [--arms a,b]

Net = sum(profit_abs) - sum(stake_amount x 2 x s) (the backtest already charged the fee). Skill is measured
on each window's candidates from the arm's own fold-class sink. Exit 5 when any window is missing.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from evaluation.pool import pool
from research.leak_oracle.cells import max_dd, skill
from research.width_oracle import common as C
from research.width_oracle.census import record, window_sink

OUT = C.RESULTS / "cells.json"


def tags_with_plans() -> list[str]:
    names = sorted(p.name[len("plan_wx_"):-len(".json")] for p in C.PLANS.glob("plan_wx_*.json"))
    return sorted({n[:-3] if n.endswith("_e0") else n for n in names})


def trades(tag: str) -> tuple[pd.DataFrame, list[str]]:
    rows, missing = [], []
    for e0 in (False, True):
        plan = json.loads((C.PLANS / f"plan_wx_{tag}{'_e0' if e0 else ''}.json").read_text())
        p = pool(plan)
        missing += [C.window_id(f, e0) for f in p["folds_missing"]]
        for t in p["trades"]:
            rows.append({**t, "window": C.window_id(t["fold_id"], e0)})
    t = pd.DataFrame(rows)
    if len(t):
        t["era"] = t["window"].map(C.era_of)
        t["close_date"] = pd.to_datetime(t["close_date"], utc=True)
    return t, missing


def cell(tag: str) -> dict:
    t, missing = trades(tag)
    out = {"missing_windows": missing, "eras": {}, "model_keys": {}}
    for w in C.windows():
        r = record(tag, w)
        out["model_keys"][w] = (r.get("model_key") or {}).get("hash") if r else None
    for era in C.ERAS:
        te = t[t["era"] == era] if len(t) else t
        wins = [w for w in C.windows() if C.era_of(w) == era]
        e = {"n_trades": int(len(te)),
             "pp": round(sum(float((record(tag, w) or {}).get("wallet_profit_pct") or 0.0) for w in wins), 3)}
        if len(te):
            gross, stake = te["profit_abs"].astype(float), te["stake_amount"].astype(float)
            e["gross"] = round(float(gross.sum()), 3)
            for bps in C.SLIPPAGE_BPS:
                net = gross - C.slippage_cost(1.0, bps) * stake
                te = te.assign(**{f"net{int(bps)}": net})
                e[f"net{int(bps)}"] = round(float(net.sum()), 3)
                e[f"net{int(bps)}_per_trade"] = round(float(net.mean()), 5)
            e["max_dd_net5"] = round(max_dd(te, "net5"), 3)
        if tag != "off":
            s = pd.concat([window_sink(tag, w) for w in wins], ignore_index=True)
            e["skill"] = skill(s)
        out["eras"][era] = e
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", default="all")
    a = ap.parse_args(argv)
    tags = tags_with_plans() if a.arms == "all" else a.arms.split(",")
    doc = json.loads(OUT.read_text()) if OUT.exists() else {}
    any_missing = False
    for tag in tags:
        c = cell(tag)
        doc[tag] = c
        if c["missing_windows"]:
            any_missing = True
            print(f"{tag}: MISSING {c['missing_windows']}")
        print(f"{tag}: " + "; ".join(f"{e} {v['n_trades']} tr net5 {v.get('net5')}" for e, v in c["eras"].items()))
    C.write_json(OUT, doc)
    print(f"cells: {len(doc)} arms -> {OUT}")
    return 5 if any_missing else 0


if __name__ == "__main__":
    sys.exit(main())
