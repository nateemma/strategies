"""058 reproduction gate (US2, research/flh/preregistration.json "gate"):

 (a) inference parity: cs_tba's PRODUCTION weights through the harness's production inference path must reproduce the
     stored 057 cs_tba predictions within 1e-5 on every scored fold (proves frames, scaling, tensors, inference);
 (b) retrain parity: a production-mode retrain of every scored fold, carded through the flh adapter, must have own-label
     and return AUC within 0.01 of the 057 cs_tba card in each judged era, on an identical set of scored bars.

Writes research/flh/repro.json; the matrix / diagnose commands refuse unless it is PASS for the current harness version.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "repro.json"
GATE_CELL = "gate_cs_tba"


def _plan() -> dict:
    from research.model_check.core.folds import load_plan

    return load_plan("cs_tba")


def _stored(fold_id: str) -> pd.DataFrame:
    from research.model_check.core.store import RUNS

    pre = json.loads((HERE / "preregistration.json").read_text())["gate"]["target"]
    t = pd.read_parquet(RUNS / pre / "predictions" / f"cs_tba__{fold_id}.parquet")
    return t.assign(date=pd.to_datetime(t["date"], utc=True))


def _eras_values(rep: dict) -> dict:
    h = next(iter(rep["heads"].values()))
    out = {}
    for era in ("early", "late"):
        s = h["skill"]["eras"].get(era) or {}
        g = lambda t: (s.get(t, {}).get("model", {}).get("auc", s.get(t, {}).get("model", {})) or {}).get("value")
        out[era] = {"own": g("own_target"), "ret": g("fwd_ret")}
    return out


def inference_parity(folds: list[dict], plan: dict) -> dict:
    from research.flh import production as PR

    res = {}
    for f in folds:
        mine = PR.infer(f, weights=PR.production_weights(f, plan))
        st = _stored(f["fold_id"])
        j = st.merge(mine, on=["date", "pair"], how="outer", indicator=True)
        both = j["_merge"] == "both"
        d = np.abs(j.loc[both, "pred__trading"].to_numpy(float) - j.loc[both, "p_buy"].to_numpy(float))
        res[f["fold_id"]] = {"bars_stored": int(len(st)), "bars_harness": int(len(mine)), "bars_both": int(both.sum()),
                             "max_abs_diff": float(np.nanmax(d)) if len(d) else None}
        print(f"   inference parity {f['fold_id']}: {res[f['fold_id']]}", flush=True)
    return res


def retrain_parity(folds: list[dict], plan: dict, tol: float) -> dict:
    from research.flh import production as PR
    from research.flh.cells import Cell, run_dir
    from research.flh.inputs import build_inputs, build_labels, inputs_dir
    from research.flh.recipe import PRODUCTION
    from research.flh.registry import label as label_entry
    from research.flh.runner import _write_json, card
    from research.model_check.adapters.nnnc import NNNCAdapter
    from research.model_check.core.store import RUNS

    cell = Cell(label="triple_barrier_atr", inputs="aro24", window=16, arch="LSTM_RAW", recipe="production",
                folds=",".join(f["fold_id"] for f in folds), mode="production")
    build_inputs("aro24")
    _, st = build_labels("triple_barrier_atr")
    d = run_dir(GATE_CELL)
    summ_p = d / "summary.json"
    summ = json.loads(summ_p.read_text()) if summ_p.exists() else {"hash": GATE_CELL, "folds": {}}
    nn = NNNCAdapter()
    arte = {}
    for f in folds:
        fid = f["fold_id"]
        arte[fid] = nn.scaler_provenance(plan, f)            # the global main_scaler, as the 057 cs_tba card (G2)
        if summ["folds"].get(fid, {}).get("status") == "ok":
            continue
        clf, tr = PR.retrain(f, d / "folds" / fid)
        p = PR.infer(f, clf)
        p.to_parquet(d / "folds" / fid / "pred.parquet", index=False)
        s = _stored(fid).merge(p, on=["date", "pair"])
        summ["folds"][fid] = {"status": "ok", "train": tr, "pred_corr_vs_production":
                              float(np.corrcoef(s["pred__trading"], s["p_buy"])[0, 1]) if len(s) > 2 else None}
        summ["label_agreement"] = 1.0
        _write_json(summ_p, summ)
        print(f"   retrain {fid}: {summ['folds'][fid]}", flush=True)
    rec = {"hash": GATE_CELL, "cell": asdict(cell), "horizon": int(label_entry("triple_barrier_atr").horizon),
           "input_columns": inputs_dir("aro24")[1], "pairs": PR.strategy(folds[0]["strategy_class"])[1]["exchange"][
               "pair_whitelist"], "recipe": PRODUCTION.as_dict(), "selftest": st, "row_filter": [["volume", "gt", 0.0]],
           "production_artefacts": arte}
    _write_json(d / "cell.json", rec)
    rep = card(cell, rec, "gate")
    target = json.loads((RUNS / json.loads((HERE / "preregistration.json").read_text())["gate"]["target"]
                         / "report.json").read_text())
    mine, ref = _eras_values(rep), _eras_values(target)
    deltas = {e: {k: (None if mine[e][k] is None or ref[e][k] is None else round(mine[e][k] - ref[e][k], 4))
                  for k in ("own", "ret")} for e in ("early", "late")}
    nbars = {"harness": rep.get("n_bars"), "card": target.get("n_bars")}
    ok = all(v is not None and abs(v) <= tol for e in deltas.values() for v in e.values()) and \
        nbars["harness"] == nbars["card"]
    return {"harness": mine, "card": ref, "deltas": deltas, "n_bars": nbars,
            "pred_corr": {k: v.get("pred_corr_vs_production") for k, v in summ["folds"].items()}, "pass": ok}


def run(fold_ids: list[str] | None = None) -> dict:
    from research.flh.cells import HARNESS_VERSION

    pre = json.loads((HERE / "preregistration.json").read_text())
    g = pre["gate"]
    plan = _plan()
    eras = pre["default_eras"]
    folds = [f for f in plan["folds"] if eras.get(f["fold_id"]) in ("early", "late")
             and (fold_ids is None or f["fold_id"] in fold_ids)]
    from research.model_check.adapters.nnnc import NNNCAdapter

    NNNCAdapter().ensure_fold_classes(plan)
    inf = inference_parity(folds, plan)
    inf_ok = all(v["max_abs_diff"] is not None and v["max_abs_diff"] <= g["inference_parity_max_abs"]
                 and v["bars_both"] == v["bars_stored"] for v in inf.values())
    rt = retrain_parity(folds, plan, g["auc_tol"]) if inf_ok else {"pass": False, "skipped": "inference parity failed"}
    out = {"harness_version": HARNESS_VERSION, "folds": [f["fold_id"] for f in folds], "inference_parity": inf,
           "inference_pass": inf_ok, "retrain_parity": rt,
           "pass": bool(inf_ok and rt["pass"] and fold_ids is None)}
    OUT.write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(f"GATE {'PASS' if out['pass'] else 'FAIL'}: inference {inf_ok}, retrain {rt.get('pass')}", flush=True)
    return out


def require_pass() -> None:
    from research.flh.cells import HARNESS_VERSION
    from research.model_check.core.spec import Refused

    if not OUT.exists():
        raise Refused("gate missing: run `python -m research.flh repro` first (research/flh/repro.json)")
    r = json.loads(OUT.read_text())
    if not r.get("pass") or r.get("harness_version") != HARNESS_VERSION:
        raise Refused(f"gate not PASS for harness version {HARNESS_VERSION} (research/flh/repro.json)")
