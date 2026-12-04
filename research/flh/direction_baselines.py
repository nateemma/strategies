"""058 m1 follow-up: linear / tree baselines for the triple-barrier direction readout
(pre-registration research/flh/direction_baselines.json). CPU only; reads finished m1 cells, fits nothing but the baselines.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.flh.direction_baselines
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.flh.direction_readout import _auc

HERE = Path(__file__).parent
RUNS = HERE / "runs"
OUT = HERE / "matrices" / "m1_tb_direction_baselines"
LABEL = "triple_barrier_atr"
DRAWS, SEED = 1000, 58


def _cells() -> list[dict]:
    from research.flh.cells import load_matrix

    m1 = {c.hash() for c in load_matrix(str(HERE / "matrices" / "m1.json")).cells}
    out = []
    for d in sorted(RUNS.iterdir()):
        cj = d / "cell.json"
        if d.name in m1 and cj.exists():
            c = json.loads(cj.read_text())
            if c["cell"]["label"] == LABEL:
                out.append({**c, "dir": d})
    return out


def _frames(c: dict) -> dict[str, pd.DataFrame]:
    from research.flh.inputs import load_inputs, load_labels
    from research.model_check.adapters.flh import add_summary

    fr = {}
    for pair in c["pairs"]:
        f, _ = load_inputs(c["cell"]["inputs"], pair)
        lab = load_labels(LABEL, pair)
        lab["date"] = pd.to_datetime(lab["date"], utc=True)
        f["date"] = pd.to_datetime(f["date"], utc=True)
        f = f.merge(lab[["date", "y", "rf"]], on="date", how="left")
        f = add_summary(f, list(c["input_columns"]), int(c["cell"]["window"]))
        f["pair"] = pair
        fr[pair] = f
    return fr


def _fit_predict(fr, cols, fold, horizon, test_keys: pd.DataFrame) -> dict[str, pd.DataFrame]:
    from research.model_check.core.baselines import _model

    allf = pd.concat(fr.values(), ignore_index=True)
    tr = allf[fold.train_mask(allf["date"], horizon) & allf["rf"].fillna(False).astype(bool) & allf["y"].isin([0, 1, 2])]
    tr = tr.dropna(subset=cols).sort_values(["pair", "date"])
    tr = tr[tr.groupby("pair").cumcount() % horizon == 0]
    te = test_keys.merge(allf[["date", "pair", *cols]], on=["date", "pair"], how="left")
    ok = np.isfinite(te[cols].to_numpy(float)).all(axis=1)
    out = {"n_train": len(tr)}
    for kind in ("linear", "tree"):
        m = _model(kind, "classification").fit(tr[cols].to_numpy(float), tr["y"].to_numpy(int))
        P = np.full((len(te), 3), np.nan)
        P[ok] = m.predict_proba(te.loc[ok, cols].to_numpy(float))
        out[kind] = pd.DataFrame({"date": te["date"], "pair": te["pair"], "p_sell": P[:, 0], "p_hold": P[:, 1],
                                  "p_buy": P[:, 2]})
    return out


def main() -> int:
    from research.model_check.core.folds import folds_for, load_plan

    pre = json.loads((HERE / "preregistration.json").read_text())
    eras = pre["default_eras"]
    folds = {f.fold_id: f for f in folds_for([load_plan("cs_tba")], {k: v for k, v in eras.items()})}
    cells = _cells()
    combos = sorted({(c["cell"]["inputs"], int(c["cell"]["window"])) for c in cells})
    # scored rows per cell (as direction_readout) and the net's scores
    base_rows: dict[tuple, list[pd.DataFrame]] = {k: [] for k in combos}
    cell_tabs = {}
    for c in cells:
        parts = []
        for fd in sorted((c["dir"] / "folds").iterdir()):
            p = fd / "pred.parquet"
            if p.exists() and fd.name in eras:
                x = pd.read_parquet(p)
                x["date"] = pd.to_datetime(x["date"], utc=True)
                x["fold"] = fd.name
                parts.append(x)
        cell_tabs[c["dir"].name] = (c, pd.concat(parts, ignore_index=True))
    # baselines per (inputs, window) and fold, predicted on the union of that combo's cells' rows
    preds: dict[tuple, dict[str, pd.DataFrame]] = {}
    ntrain: dict[str, dict] = {}
    for inp, W in combos:
        cs = [cell_tabs[h] for h in cell_tabs if (cell_tabs[h][0]["cell"]["inputs"], int(cell_tabs[h][0]["cell"]["window"])) == (inp, W)]
        c0 = cs[0][0]
        cols = [x for x in __import__("research.model_check.adapters.flh", fromlist=["summary_columns"]).summary_columns(
            list(c0["input_columns"]), W)]
        fr = _frames(c0)
        keys = pd.concat([t[["date", "pair", "fold"]] for _, t in cs]).drop_duplicates(["date", "pair"])
        lin, tre = [], []
        for fid, g in keys.groupby("fold"):
            r = _fit_predict(fr, cols, folds[fid], int(c0["horizon"]), g[["date", "pair"]].reset_index(drop=True))
            ntrain.setdefault(f"{inp}_W{W}", {})[fid] = r["n_train"]
            lin.append(r["linear"]); tre.append(r["tree"])
            print(f"   {inp} W{W} {fid}: train rows {r['n_train']}", flush=True)
        preds[(inp, W)] = {"linear": pd.concat(lin, ignore_index=True), "tree": pd.concat(tre, ignore_index=True)}
        del fr

    from research.flh.inputs import load_labels

    labs = {}
    rng_master = np.random.default_rng(SEED)
    res = {"preregistration": "research/flh/direction_baselines.json", "n_train": ntrain, "baselines": {}, "cells": []}
    for h, (c, t) in sorted(cell_tabs.items()):
        key = (c["cell"]["inputs"], int(c["cell"]["window"]))
        x = t.copy()
        for kind in ("linear", "tree"):
            b = preds[key][kind].rename(columns={k: f"{kind}_{k}" for k in ("p_sell", "p_hold", "p_buy")})
            x = x.merge(b, on=["date", "pair"], how="left")
        lp = []
        for pair, g in x.groupby("pair"):
            if pair not in labs:
                lb = load_labels(LABEL, pair)
                lb["date"] = pd.to_datetime(lb["date"], utc=True)
                labs[pair] = lb
            lp.append(g.merge(labs[pair][["date", "y", "rf"]], on="date", how="inner"))
        x = pd.concat(lp, ignore_index=True)
        x = x[x["rf"] & x["y"].isin([0, 1, 2])]
        x["era"] = x["fold"].map(eras)
        rec = {"hash": h, "inputs": key[0], "window": key[1], "arch": c["cell"]["arch"], "size": c["cell"]["size"]}
        for era in ("early", "late"):
            e = x[(x["era"] == era) & (x["y"] != 1)].dropna(subset=["linear_p_buy", "tree_p_buy"])
            pos = (e["y"] == 2).to_numpy()
            s = {"net": (e["p_buy"] - e["p_sell"]).to_numpy(),
                 "linear": (e["linear_p_buy"] - e["linear_p_sell"]).to_numpy(),
                 "tree": (e["tree_p_buy"] - e["tree_p_sell"]).to_numpy()}
            a = {k: _auc(v, pos) for k, v in s.items()}
            best = max(("linear", "tree"), key=lambda k: a[k])
            # paired day-block bootstrap
            day = e["date"].dt.floor("D").to_numpy()
            days, inv = np.unique(day, return_inverse=True)
            idx = [np.flatnonzero(inv == k) for k in range(len(days))]
            rng = np.random.default_rng(SEED)
            bs = {k: [] for k in ("net", "linear", "tree", "diff")}
            for _ in range(DRAWS):
                pk = np.concatenate([idx[k] for k in rng.integers(0, len(days), len(days))])
                v = {k: _auc(s[k][pk], pos[pk]) for k in ("net", "linear", "tree")}
                for k in v:
                    bs[k].append(v[k])
                bs["diff"].append(v["net"] - v[best])
            ci = lambda L: [round(float(np.nanpercentile(L, 2.5)), 4), round(float(np.nanpercentile(L, 97.5)), 4)]
            # move AUC (liveness) on all rows of the era
            ea = x[x["era"] == era].dropna(subset=["linear_p_hold", "tree_p_hold"])
            mv = ea["y"].to_numpy() != 1
            rec[era] = {"n": int(len(e)), "net": round(a["net"], 4), "linear": round(a["linear"], 4),
                        "tree": round(a["tree"], 4), "best": best, "diff": round(a["net"] - a[best], 4),
                        "diff_ci": ci(bs["diff"]), "linear_ci": ci(bs["linear"]), "tree_ci": ci(bs["tree"]),
                        "move_linear": round(_auc(1 - ea["linear_p_hold"].to_numpy(), mv), 4),
                        "move_tree": round(_auc(1 - ea["tree_p_hold"].to_numpy(), mv), 4)}
        res["cells"].append(rec)
        print(h, key, rec["arch"], rec["size"], {k: (rec[k]["net"], rec[k]["linear"], rec[k]["tree"], rec[k]["diff_ci"])
                                                 for k in ("early", "late")}, flush=True)
    # baseline summary per combo (from the first cell of each combo: same baseline predictions, rows may differ slightly)
    for r in res["cells"]:
        k = f"{r['inputs']}_W{r['window']}"
        if k not in res["baselines"]:
            res["baselines"][k] = {era: {q: r[era][q] for q in ("linear", "linear_ci", "tree", "tree_ci", "move_linear",
                                                                 "move_tree")} for era in ("early", "late")}
    live = all(v[era][m] > 0.55 for v in res["baselines"].values() for era in ("early", "late")
               for m in ("move_linear", "move_tree"))
    beyond = [r for r in res["cells"] if all(r[e]["diff_ci"][0] > 0 for e in ("early", "late"))]
    matched = any(all(v[e][q][0] > 0.5 for e in ("early", "late"))
                  for v in res["baselines"].values() for q in ("linear_ci", "tree_ci"))
    res["instrument_pass"] = live
    res["verdict"] = ("INSTRUMENT_FAILED" if not live else "BEYOND_BASELINES" if beyond else
                      "MATCHED" if matched else "NONE")
    res["n_beyond"] = len(beyond)
    OUT.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")
    f = lambda v, c: f"{v:.3f} [{c[0]:.3f}, {c[1]:.3f}]"
    L = [f"# 058 m1: TB direction — nets vs linear / tree baselines", "",
         f"Pre-registration research/flh/direction_baselines.json. **Verdict: {res['verdict']}** "
         f"({len(beyond)}/{len(res['cells'])} cells beat the best baseline with CI > 0 in both eras). "
         f"Instrument (baseline move AUC > 0.55): {'PASS' if live else 'FAIL'}.", "",
         "## Baselines (direction AUC, buy vs sell, hold dropped; move AUC)", "",
         "| inputs W | linear early | linear late | tree early | tree late | move lin e/l | move tree e/l |",
         "|---|---|---|---|---|---|---|"]
    for k, v in sorted(res["baselines"].items()):
        e, l = v["early"], v["late"]
        L.append(f"| {k} | {f(e['linear'], e['linear_ci'])} | {f(l['linear'], l['linear_ci'])} | {f(e['tree'], e['tree_ci'])} | "
                 f"{f(l['tree'], l['tree_ci'])} | {e['move_linear']:.3f}/{l['move_linear']:.3f} | {e['move_tree']:.3f}/{l['move_tree']:.3f} |")
    if live:
        L += ["", "## Nets minus best baseline (direction AUC)", "",
              "| inputs W | arch/size | net e/l | best e/l | diff early | diff late |", "|---|---|---|---|---|---|"]
        for r in sorted(res["cells"], key=lambda r: (r["inputs"], r["window"], r["arch"], r["size"])):
            e, l = r["early"], r["late"]
            L.append(f"| {r['inputs']} W{r['window']} | {r['arch']}/{r['size']} | {e['net']:.3f}/{l['net']:.3f} | "
                     f"{e['best']} {e[e['best']]:.3f} / {l['best']} {l[l['best']]:.3f} | {f(e['diff'], e['diff_ci'])} | {f(l['diff'], l['diff_ci'])} |")
    OUT.with_suffix(".md").write_text("\n".join(L) + "\n")
    print(res["verdict"], len(beyond))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
