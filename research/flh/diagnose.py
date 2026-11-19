"""058 recipe diagnosis (US3, research R7; Constitution VI / VIII).

1. diagnostics first: the production recipe on the bar's cell (preregistration "recipe_bar"), recording per-fold class
   shares, per-class prediction spread, per-epoch curves, best epoch, focal alpha / gamma;
2. then the declared variants (recipes/variants_v1.json), in file order, one parameter space at a time, each as a cell
   carded against the same-window tree; stop at the first that meets the bar and adopt it as `harness-v1`
   (recipes/harness-v1.json). Writes research/flh/diagnosis/<label>.json + .md.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _own(rep: dict) -> dict:
    h = rep["heads"]["buy"]
    out = {}
    for era in ("early", "late"):
        s = (h["skill"]["eras"].get(era) or {}).get("own_target", {})
        g = lambda k: (s.get(k, {}).get("auc", s.get(k, {})) or {}).get("value")
        out[era] = {"model": g("model"), "tree": g("tree"), "linear": g("linear")}
    return out


def _class_spread(run: Path, fold_ids: list[str], label: str, pairs: list[str]) -> dict:
    import pandas as pd
    from research.flh.inputs import load_labels

    lab = pd.concat([load_labels(label, p).assign(pair=p) for p in pairs])
    out = {}
    for fid in fold_ids:
        p = pd.read_parquet(run / "folds" / fid / "pred.parquet").merge(
            lab.assign(date=pd.to_datetime(lab["date"], utc=True)), on=["date", "pair"])
        out[fid] = {c: {"share": round(float((p.y == v).mean()), 4),
                        "p_buy_mean": round(float(p.loc[p.y == v, "p_buy"].mean()), 4),
                        "p_buy_sd": round(float(p.loc[p.y == v, "p_buy"].std()), 4)}
                    for c, v in (("sell", 0), ("hold", 1), ("buy", 2))}
    return out


def run(label: str | None = None, inputs: str | None = None, window: int | None = None,
        variants: str | None = None) -> dict:
    from research.flh import recipe as R
    from research.flh.cells import PREREG, Cell, run_dir
    from research.flh.runner import run_cell

    bar = json.loads(PREREG.read_text())["recipe_bar"]
    label, inputs, window = label or bar["label"], inputs or bar["inputs"], window or bar["window"]
    vpath = Path(variants) if variants else HERE / "recipes" / "variants_v1.json"
    tol = 0.01
    rows = []

    def one(recipe_name: str) -> dict:
        c = Cell(label=label, inputs=inputs, window=window, arch="LSTM_RAW", recipe=recipe_name, folds=bar["folds"])
        line = run_cell(c, "diag")
        from research.model_check.core.store import RUNS

        rep = json.loads((RUNS / f"flh__{line['hash']}__diag" / "report.json").read_text())
        own = _own(rep)
        meets = all(own[e]["model"] is not None and own[e]["tree"] is not None
                    and own[e]["model"] >= own[e]["tree"] - tol for e in ("early", "late"))
        summ = json.loads((run_dir(line["hash"]) / "summary.json").read_text())
        return {"recipe": recipe_name, "hash": line["hash"], "own_auc": own, "meets_bar": meets,
                "best_epochs": {f: v["train"]["best_epoch"] for f, v in summ["folds"].items()},
                "epochs_run": {f: v["train"]["epochs_run"] for f, v in summ["folds"].items()},
                "pred_sd_buy": {f: round(v["pred_sd_buy"], 4) for f, v in summ["folds"].items()},
                "focal": {f: [v["train"]["alpha"], v["train"]["gamma"]] for f, v in summ["folds"].items()},
                "counts": {f: v["counts"] for f, v in summ["folds"].items()}}

    base = one("production")
    c = Cell(label=label, inputs=inputs, window=window, arch="LSTM_RAW", folds=bar["folds"])
    rec = json.loads((run_dir(base["hash"]) / "cell.json").read_text())
    base["class_spread"] = _class_spread(run_dir(base["hash"]), c.fold_ids(), label, rec["pairs"])
    rows.append(base)
    adopted = "production" if base["meets_bar"] else None
    if adopted:
        (HERE / "recipes" / "harness-v1.json").write_text(json.dumps({**R.PRODUCTION.as_dict(), "name": "harness-v1",
                                                                      "adopted_from": "production"}, indent=1) + "\n")
    if adopted is None:
        spec = json.loads(vpath.read_text())
        for v in spec["variants"]:
            r = replace(R.PRODUCTION, **{k: v[k] for k in v if k not in ("space", "why")})
            R.RECIPES[r.name] = r
            row = one(r.name)
            row["space"], row["why"] = v.get("space"), v.get("why")
            rows.append(row)
            if row["meets_bar"]:
                adopted = r.name
                (HERE / "recipes" / "harness-v1.json").write_text(json.dumps({**r.as_dict(), "name": "harness-v1",
                                                                              "adopted_from": r.name}, indent=1) + "\n")
                break
    out = {"label": label, "inputs": inputs, "window": window, "bar": bar, "rows": rows, "adopted": adopted}
    d = HERE / "diagnosis"
    d.mkdir(exist_ok=True)
    (d / f"{label}.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    md = [f"# Recipe diagnosis: {label} ({inputs}, W{window})", "",
          "| recipe | space | own AUC early (model / tree / linear) | own AUC late | meets bar | best epochs | pred sd |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda e: " / ".join("n/a" if r["own_auc"][e][k] is None else f"{r['own_auc'][e][k]:.3f}"
                                 for k in ("model", "tree", "linear"))
        md.append(f"| {r['recipe']} | {r.get('space', '-')} | {f('early')} | {f('late')} | {r['meets_bar']} | "
                  f"{list(r['best_epochs'].values())} | {np.round(list(r['pred_sd_buy'].values()), 3).tolist()} |")
    md += ["", f"Adopted: **{adopted or 'none — no declared variant meets the bar; the user decides next'}**"]
    (d / f"{label}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return out
