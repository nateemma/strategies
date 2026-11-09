"""043 T024: one sweep cell per arm x era -- trades, gross / net P&L, drawdown, realised skill.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.leak_oracle.cells [--arms a,b]

Net = sum(profit_abs) - sum(stake_amount x 2 x s) (the backtest already charged the fee). Realised
skill is measured on each window's candidates from the arm's OWN fold sinks (the window's own
backtest file), so a mismatch with the census would show.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from evaluation.pool import pool
from research.leak_oracle import common as C
from research.leak_oracle.calibrate import balanced_accuracy
from research.leak_oracle.census import pair_of
from research.leak_oracle.generate import arms

OUT = C.RESULTS / "cells.json"


def trades(tag: str) -> tuple[pd.DataFrame, list[str]]:
    rows, missing = [], []
    for name in (f"plan_lo{C.SFX}_{tag}.json", f"plan_lo{C.SFX}_{tag}_e0.json"):
        p = pool(json.loads((C.PLANS / name).read_text()))
        missing += p["folds_missing"]
        rows += p["trades"]
    t = pd.DataFrame(rows)
    if len(t):
        t["era"] = t["fold_id"].map(C.era_of)
        t["close_date"] = pd.to_datetime(t["close_date"], utc=True)
    return t, missing


def window_sink(cls: str, window: str) -> pd.DataFrame:
    """The candidates of `window` from the backtest of that window (the shortest sink file covering it)."""
    a, b = C.windows()[window]
    last_needed = b - pd.Timedelta(minutes=15)
    best = {}
    for p in (C.SINK / cls).glob("*.feather"):
        pair, first, last = p.stem.split("__")
        f, l = pd.Timestamp(first, tz="UTC"), pd.Timestamp(last, tz="UTC")
        if f <= a and l >= last_needed:
            span = l - f
            if pair not in best or span < best[pair][0]:
                best[pair] = (span, p)
    parts = []
    for pair, (_, p) in best.items():
        d = pd.read_feather(p)
        d["date"] = pd.to_datetime(d["date"], utc=True)
        d = d[(d["date"] >= a) & (d["date"] < b)]
        d["pair"] = pair_of(p.stem)
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def skill(s: pd.DataFrame) -> dict:
    if not len(s):
        return {"n_candidates": 0, "BA": None, "accuracy": None, "precision": None}
    fin = s[np.isfinite(s["r"])]
    bit, ob = fin["bit"].to_numpy(bool), fin["oracle_bit"].to_numpy(bool)
    return {"n_candidates": int(len(s)), "BA": round(balanced_accuracy(bit, ob), 4),
            "accuracy": round(float((bit == ob).mean()), 4),
            "precision": round(float(bit[ob].mean()), 4) if ob.any() else None,
            "pass_rate": round(float(ob.mean()), 4), "n_entered": int(s["entered"].sum())}


def max_dd(t: pd.DataFrame, col: str) -> float:
    if not len(t):
        return 0.0
    cum = t.sort_values("close_date")[col].cumsum().to_numpy()
    return float(np.max(np.maximum.accumulate(np.r_[0.0, cum])[1:] - cum).clip(min=0))


def cell(tag: str, cls: str, cfg: dict) -> dict:
    t, missing = trades(tag)
    out = {"class": cls, "oracle": cfg, "missing_windows": missing, "eras": {}}
    for era in C.ERAS:
        te = t[t["era"] == era] if len(t) else t
        e = {"n_trades": int(len(te))}
        if len(te):
            gross = te["profit_abs"].astype(float)
            stake = te["stake_amount"].astype(float)
            e["gross"] = round(float(gross.sum()), 3)
            for bps in C.SLIPPAGE_BPS:
                net = gross - C.slippage_cost(1.0, bps) * stake
                te = te.assign(**{f"net{int(bps)}": net})
                e[f"net{int(bps)}"] = round(float(net.sum()), 3)
                e[f"net{int(bps)}_per_trade"] = round(float(net.mean()), 5)
            e["max_dd_net5"] = round(max_dd(te, "net5"), 3)
        if cfg["mode"] != "off":
            wins = [w for w in C.windows() if C.era_of(w) == era]
            s = pd.concat([window_sink(cls, w) for w in wins], ignore_index=True)
            e["skill"] = skill(s)
        out["eras"][era] = e
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", default="all")
    a = ap.parse_args(argv)
    calib = json.loads(C.CALIBRATION.read_text()) if C.CALIBRATION.exists() else None
    all_arms = arms(C.prereg(), calib)
    tags = list(all_arms) if a.arms == "all" else a.arms.split(",")
    doc = json.loads(OUT.read_text()) if OUT.exists() else {}
    any_missing = False
    for tag in tags:
        cls, cfg = all_arms[tag]
        if not (C.PLANS / f"plan_lo{C.SFX}_{tag}.json").exists():
            print(f"skip {tag}: no plan"); any_missing = True; continue
        c = cell(tag, cls, cfg)
        doc[tag] = c
        if c["missing_windows"]:
            any_missing = True
            print(f"{tag}: MISSING {c['missing_windows']}")
    C.write_json(OUT, doc)
    print(f"cells: {len(doc)} arms -> {OUT}")
    return 5 if any_missing else 0


if __name__ == "__main__":
    sys.exit(main())
