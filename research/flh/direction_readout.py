"""058 m1: triple-barrier direction readout (user 2026-11-19: "add a TB direction readout (buy vs sell, hold rows
dropped) to the m1 report"). Descriptive, read-only over finished m1 cells' stored predictions; nothing is judged.

Per triple_barrier_atr cell and era (preregistration default_eras):
  direction AUC = AUC of (p_buy - p_sell) for y=buy vs y=sell, hold rows dropped
  move AUC      = AUC of (1 - p_hold) for y in {buy, sell} vs y=hold (contrast: volatility, not direction)
95% CI: 1000 day-block bootstrap draws (seed 58). Rows: the label's row filter (rf) and the cell's scored bars.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.flh.direction_readout
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).parent
RUNS = HERE / "runs"
OUT = HERE / "matrices" / "m1_tb_direction"
LABEL = "triple_barrier_atr"


def _auc(s: np.ndarray, pos: np.ndarray) -> float:
    n1 = pos.sum()
    n0 = len(pos) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _boot(s, pos, day, rng, n=1000):
    days, inv = np.unique(day, return_inverse=True)
    idx = [np.flatnonzero(inv == k) for k in range(len(days))]
    out = []
    for _ in range(n):
        pick = np.concatenate([idx[k] for k in rng.integers(0, len(days), len(days))])
        out.append(_auc(s[pick], pos[pick]))
    return [round(float(np.nanpercentile(out, 2.5)), 4), round(float(np.nanpercentile(out, 97.5)), 4)]


def main() -> int:
    from research.flh.inputs import load_labels

    eras = json.loads((HERE / "preregistration.json").read_text())["default_eras"]
    from research.flh.cells import load_matrix

    m1 = {c.hash() for c in load_matrix(str(HERE / "matrices" / "m1.json")).cells}
    lab_cache: dict[str, pd.DataFrame] = {}
    rows = []
    for d in sorted(RUNS.iterdir()):
        cj = d / "cell.json"
        if not cj.exists():
            continue
        c = json.loads(cj.read_text())["cell"]
        if c["label"] != LABEL or d.name not in m1:
            continue
        preds = []
        for f in sorted((d / "folds").iterdir()):
            p = f / "pred.parquet"
            if p.exists() and f.name in eras:
                x = pd.read_parquet(p)
                x["era"] = eras[f.name]
                preds.append(x)
        if not preds:
            continue
        pr = pd.concat(preds, ignore_index=True)
        pr["date"] = pd.to_datetime(pr["date"], utc=True)
        parts = []
        for pair, g in pr.groupby("pair"):
            if pair not in lab_cache:
                lb = load_labels(LABEL, pair)
                lb["date"] = pd.to_datetime(lb["date"], utc=True).astype(g["date"].dtype)
                lab_cache[pair] = lb
            parts.append(g.merge(lab_cache[pair], on="date", how="inner"))
        x = pd.concat(parts, ignore_index=True)
        x = x[x["rf"] & x["y"].isin([0, 1, 2])]
        rng = np.random.default_rng(58)
        rec = {"hash": d.name, "inputs": c["inputs"], "window": c["window"], "arch": c["arch"], "size": c["size"]}
        for era in ("early", "late"):
            e = x[x["era"] == era]
            day = e["date"].dt.floor("D").to_numpy()
            dm = e["y"].isin([0, 2]).to_numpy()
            sd = (e["p_buy"] - e["p_sell"]).to_numpy()[dm]
            pd_ = (e["y"].to_numpy()[dm] == 2)
            sm = 1 - e["p_hold"].to_numpy()
            pm = e["y"].to_numpy() != 1
            rec[era] = {"n_dir": int(dm.sum()), "buy_share": round(float(pd_.mean()), 4),
                        "dir_auc": round(_auc(sd, pd_), 4), "dir_ci": _boot(sd, pd_, day[dm], rng),
                        "move_auc": round(_auc(sm, pm), 4), "move_ci": _boot(sm, pm, day, rng)}
        rows.append(rec)
        print(d.name, c["inputs"], c["window"], c["arch"], c["size"],
              {k: (rec[k]["dir_auc"], rec[k]["move_auc"]) for k in ("early", "late")}, flush=True)
    OUT.with_suffix(".json").write_text(json.dumps({"label": LABEL, "cells": rows}, indent=1) + "\n")
    f = lambda v, ci: f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
    lines = ["# 058 m1: triple-barrier direction readout (descriptive)", "",
             "Direction = AUC of p_buy − p_sell on buy vs sell rows (hold dropped). Move = AUC of 1 − p_hold, "
             "buy/sell vs hold. 95% day-block bootstrap CIs. Not judged.", "",
             "| inputs | W | arch/size | direction early | direction late | move early | move late |",
             "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["inputs"], r["window"], r["arch"], r["size"])):
        e, l = r["early"], r["late"]
        lines.append(f"| {r['inputs']} | {r['window']} | {r['arch']}/{r['size']} | {f(e['dir_auc'], e['dir_ci'])} | "
                     f"{f(l['dir_auc'], l['dir_ci'])} | {f(e['move_auc'], e['move_ci'])} | {f(l['move_auc'], l['move_ci'])} |")
    both = [r for r in rows if all(r[k]["dir_ci"][0] > 0.5 for k in ("early", "late"))]
    lines += ["", f"- direction CI above 0.5 in both eras: {len(both)} / {len(rows)} cells "
              f"({', '.join(r['arch'] + '/' + r['size'] + ' ' + r['inputs'] + ' W' + str(r['window']) for r in both) or '-'})"]
    OUT.with_suffix(".md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
