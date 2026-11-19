"""058 cell runner: build / check caches, train + predict each fold (harness mode), store everything in the cell's run
dir, then run the 057 card on it through the `flh` adapter (in-process, harness pre-registration)."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd


def _write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=str) + "\n")


def prepare(cell) -> dict:
    """caches (built if missing), self-test gate, cell.json; returns the cell record"""
    from research.flh.cells import run_dir
    from research.flh.inputs import Provider, build_inputs, build_labels, inputs_dir
    from research.flh.recipe import get as get_recipe
    from research.flh.registry import inputs as inputs_entry
    from research.flh.registry import label as label_entry

    le = label_entry(cell.label)
    if cell.label_params:
        raise NotImplementedError("label_params: register a named label instead (keeps the cache key explicit)")
    build_inputs(cell.inputs)
    _, st = build_labels(cell.label)
    if st is not None and not st["pass"]:
        raise RuntimeError(f"label {cell.label} failed its look-ahead self-test: {st}")
    _, cols = inputs_dir(cell.inputs)
    h = cell.hash()
    rec = {"hash": h, "cell": asdict(cell), "horizon": int(le.horizon), "input_columns": cols,
           "pairs": Provider(inputs_entry(cell.inputs).strategy).pairs(), "recipe": get_recipe(cell.recipe).as_dict(),
           "selftest": st, "row_filter": list(le.row_filter)}
    _write_json(run_dir(h) / "cell.json", rec)
    return rec


def train_cell(cell, rec: dict) -> dict:
    from research.flh.cells import fold_plan, run_dir
    from research.flh.recipe import get as get_recipe
    from research.flh.train import build_model, predict_test, train_fold
    from research.flh.windows import fold_data, load_pairs

    d = run_dir(rec["hash"])
    sp = d / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {"hash": rec["hash"], "folds": {}}
    recipe = get_recipe(cell.recipe)
    data, cols = load_pairs(cell.inputs, cell.label, rec["pairs"])
    for f in fold_plan(cell.fold_ids()):
        fid = f["fold_id"]
        if summ["folds"].get(fid, {}).get("status") == "ok":
            continue
        t0 = time.time()
        print(f"   [{rec['hash']}] {fid}: data", flush=True)
        fd = fold_data(data, f, rec["horizon"], cell.window, recipe.val_fraction, use_row_filter=bool(rec["row_filter"]))
        fdir = d / "folds" / fid
        _write_json(fdir / "scaler.json", {"centre": fd.centre.tolist(), "scale": fd.scale.tolist(),
                                           "fit_start": fd.fit_start, "fit_end": fd.fit_end, "columns": cols})
        model = build_model(cell.arch, cell.size, cell.window, len(cols), cell.seed)
        tr = train_fold(model, fd, recipe, cell.seed, fdir)
        p = predict_test(model, fd)
        pi, t = fd.windows("test")
        pd.DataFrame({"date": pd.to_datetime([data[i].date[j] for i, j in zip(pi, t)], utc=True),
                      "pair": [data[i].pair for i in pi],
                      "p_sell": p[:, 0], "p_hold": p[:, 1], "p_buy": p[:, 2]}).to_parquet(fdir / "pred.parquet",
                                                                                         index=False)
        summ["folds"][fid] = {"status": "ok", "counts": fd.counts(), "train": tr,
                              "pred_sd_buy": float(np.std(p[:, 2])), "seconds": round(time.time() - t0, 1)}
        summ["label_agreement"] = 1.0
        _write_json(sp, summ)
        print(f"   [{rec['hash']}] {fid}: done {summ['folds'][fid]['seconds']} s, best epoch {tr['best_epoch']}"
              f"/{tr['epochs_run']}, pred sd {summ['folds'][fid]['pred_sd_buy']:.4f}", flush=True)
    return summ


def card(cell, rec: dict, matrix: str = "adhoc", out: Path | None = None) -> dict:
    from research.flh.cells import PREREG, fold_plan, run_dir
    from research.model_check import pipeline as P

    plan = {"run_id": matrix, "flh_cell": rec["hash"], "folds": fold_plan(cell.fold_ids())}
    pp = run_dir(rec["hash"]) / "plan.json"
    _write_json(pp, plan)
    cx = P.Context("flh", str(pp), [], None, prereg=PREREG, out=out)
    bars = cx.prereg["replay"]["bars"]
    P.predict(cx, bars)
    P.inputs(cx)
    rep = P.score(cx)
    P.card(cx)
    return rep


def run_cell(cell, matrix: str = "adhoc") -> dict:
    rec = prepare(cell)
    summ = train_cell(cell, rec)
    rep = card(cell, rec, matrix)
    h = rep["heads"]["buy"]
    line = {"hash": rec["hash"], "verdict": h["verdict"]["verdict"],
            "seconds": round(sum(f["seconds"] for f in summ["folds"].values()), 1)}
    for era in ("early", "late"):
        s = h["skill"]["eras"].get(era) or {}
        line[era] = {k: (s.get(t, {}).get(k, {}).get("auc", s.get(t, {}).get(k, {})) or {}).get("value")
                     for t, k in (("own_target", "model"), ("fwd_ret", "model"), ("fwd_ret", "linear"),
                                  ("fwd_ret", "tree"))}
    print(f"CELL {json.dumps(line)}", flush=True)
    return line


def replay_fold(rec: dict, fold: dict, n_bars: int) -> pd.DataFrame:
    """057 replay: rebuild the fold's model from saved weights + scaler and re-predict the first test bars"""
    from research.flh.cells import Cell
    from research.flh.train import build_model, predict_test
    from research.flh.windows import fold_data, load_pairs

    cell = Cell(**rec["cell"])
    fdir = Path(rec["dir"]) / "folds" / fold["fold_id"]
    start = pd.Timestamp(fold["test_start"], tz="UTC")
    if cell.mode == "production":                       # the gate: the strategy's own inference on the saved weights
        from research.flh import production as PR
        from research.model_check.core.folds import load_plan

        pf = next(f for f in load_plan("cs_tba")["folds"] if f["fold_id"] == fold["fold_id"])
        end = start + pd.Timedelta(days=max(2, n_bars // 96 + 1))
        p = PR.infer(pf, weights=next(fdir.glob("*.safetensors")),
                     timerange=f"{start:%Y%m%d}-{end:%Y%m%d}", test_end=str(end))
        return pd.DataFrame({"date": p["date"], "pair": p["pair"], "pred__buy": p["p_buy"]})
    sc = json.loads((fdir / "scaler.json").read_text())
    data, cols = load_pairs(cell.inputs, cell.label, rec["pairs"])
    short = dict(fold, test_end=str((start + pd.Timedelta(days=max(2, n_bars // 96 + 1))).date()))
    fd = fold_data(data, short, rec["horizon"], cell.window, test_only=True,
                   scaler=(np.asarray(sc["centre"], np.float32), np.asarray(sc["scale"], np.float32),
                           sc["fit_start"], sc["fit_end"]))
    model = build_model(cell.arch, cell.size, cell.window, len(cols), cell.seed)
    model.load_weights(str(fdir / "weights.safetensors"))
    p = predict_test(model, fd)
    pi, t = fd.windows("test")
    return pd.DataFrame({"date": pd.to_datetime([data[i].date[j] for i, j in zip(pi, t)], utc=True),
                         "pair": [data[i].pair for i in pi], "pred__buy": p[:, 2]})
