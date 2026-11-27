"""058 long-context check (CPU, minutes): do summaries of the last 256 / 1024 bars give the 057 card's own linear and
tree baselines return AUC over the last 64? Pre-registered in research/flh/long_context.json (gates m1's W256 cells).

    cd user_data/strategies && OMP_NUM_THREADS=4 PYTHONPATH=.:evaluation ../../.venv/bin/python research/flh/long_context.py

(run by path, not `-m research.flh...`, so the queue's `pgrep -f "research[.]flh"` doesn't take it for the GPU matrix).
Writes research/flh/diagnosis/long_context.{json,md}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "evaluation")]
H = 48
ARMS = (16, 64, 256, 1024)


def _pair(pair: str, labels: list[str], spans: list[tuple]):
    from research.flh.inputs import load_inputs, load_labels
    from research.model_check.adapters.flh import add_summary, summary_columns

    X, base = load_inputs("raw8", pair)
    X["date"] = pd.to_datetime(X["date"], utc=True)
    o, c = X["open"].to_numpy(float), X["close"].to_numpy(float)
    fwd = np.full(len(X), np.nan)
    fwd[: len(X) - H] = np.log(c[H:] / o[1: len(X) - H + 1])
    out = X[["date"]].copy()
    out["pair"], out["fwd_ret"] = pair, fwd
    cols = {}
    for W in ARMS:
        cols[W] = summary_columns(base, W)
        s = add_summary(X[base].copy(), base, W)
        out = pd.concat([out, s[cols[W]].add_prefix(f"w{W}__")], axis=1)
        cols[W] = [f"w{W}__{x}" for x in cols[W]]
    keep = np.arange(len(X)) % H == 0                      # training rows: every 48th bar per pair (card rule)
    out["is_train_row"] = keep.copy()
    for a, b in spans:
        keep |= ((X["date"] >= a) & (X["date"] < b)).to_numpy()
    out = out[keep].copy()
    out[[c for W in ARMS for c in cols[W]]] = out[[c for W in ARMS for c in cols[W]]].astype(np.float32)
    for lab in labels:
        L = load_labels(lab, pair)
        L["date"] = pd.to_datetime(L["date"], utc=True)
        out = out.merge(L[["date", "y"]].rename(columns={"y": f"y__{lab}"}), on="date", how="left")
    return out, cols


def main() -> int:
    from research.flh.cells import fold_plan
    from research.flh.inputs import Provider
    from research.model_check.core.baselines import _model, day_permute
    from research.model_check.core.folds import Fold
    from research.model_check.core.stats import Days, score_ci

    pre = json.loads((HERE / "long_context.json").read_text())
    prf = json.loads((HERE / "preregistration.json").read_text())
    eras, labels = prf["default_eras"], pre["labels"]
    folds = fold_plan(prf["screen_folds"])
    spans = [(pd.Timestamp(f["test_start"], tz="UTC"), pd.Timestamp(f["test_end"], tz="UTC")) for f in folds]
    tabs = [_pair(p, labels, spans) for p in Provider("NNNC_A_Raw_Open").pairs()]
    cols = tabs[0][1]
    D = pd.concat([t for t, _ in tabs], ignore_index=True)
    allc = [c for W in ARMS for c in cols[W]]
    D = D[np.isfinite(D[allc].to_numpy(float)).all(axis=1)].reset_index(drop=True)   # same rows for every arm
    print(f"rows with every W1024 feature finite: {len(D)}", flush=True)
    P = []
    for f in folds:
        fo = Fold(plan="long_context", fold_id=f["fold_id"], era=eras[f["fold_id"]], raw=f,
                  **{k: pd.Timestamp(f[k], tz="UTC") for k in ("train_start", "train_end", "test_start", "test_end")})
        te = D[fo.test_mask(D["date"]) & np.isfinite(D.fwd_ret)]
        for lab in labels:
            t = te[te[f"y__{lab}"] >= 0]
            out = t[["date", "pair", "fwd_ret"]].copy()
            out["label"], out["fold"], out["era"] = lab, fo.fold_id, fo.era
            out["own"] = (t[f"y__{lab}"] == 2).astype(float)
            tr = D[D.is_train_row & fo.train_mask(D["date"], H, 15) & (D[f"y__{lab}"] >= 0)]
            y = (tr[f"y__{lab}"] == 2).astype(int).to_numpy()
            for W in ARMS:
                for kind in ("linear", "tree"):
                    est = _model(kind, "classification").fit(tr[cols[W]].to_numpy(float), y)
                    out[f"p__{kind}__{W}"] = est.predict_proba(t[cols[W]].to_numpy(float))[:, 1]
            o = np.lexsort((out["pair"].to_numpy(), out["date"].to_numpy()))
            perm = np.empty(len(out))
            perm[o] = day_permute(out["p__tree__256"].to_numpy(float)[o], out["date"].iloc[o].reset_index(drop=True),
                                  np.random.default_rng(1))
            out["p__null"] = perm
            P.append(out)
            print(f"{fo.fold_id} {lab}: train {len(tr)} test {len(t)}", flush=True)
    P = pd.concat(P, ignore_index=True)
    res = {"rows": int(len(D)), "labels": {}}
    for lab in labels:
        r = {}
        for era in ("early", "late"):
            g = P[(P.label == lab) & (P.era == era)]
            days, fr, own = Days.of(g["date"]), g.fwd_ret.to_numpy(float), g.own.to_numpy(float)
            e = {"null_tree256_ret_auc": score_ci(days, g.p__null.to_numpy(float), fr, "auc")}
            for kind in ("linear", "tree"):
                s = {W: g[f"p__{kind}__{W}"].to_numpy(float) for W in ARMS}
                e[kind] = {f"W{W}": {"ret_auc": score_ci(days, s[W], fr, "auc"), "own_auc": score_ci(days, s[W], own, "auc")}
                           for W in ARMS}
                for a, b in ((256, 64), (64, 16), (1024, 256)):
                    e[kind][f"W{a}_minus_W{b}"] = score_ci(days, s[a], fr, "auc", against=(s[b], 0.0))
            r[era] = e
        res["labels"][lab] = r
    live = all(abs(res["labels"][l][e]["null_tree256_ret_auc"]["value"] - 0.5) <= 0.01
               for l in labels for e in ("early", "late"))
    res["instrument_liveness_pass"] = live
    verdict = {}
    for lab in pre["judged_labels"]:
        ok = []
        for kind in ("linear", "tree"):
            d = [res["labels"][lab][e][kind]["W256_minus_W64"] for e in ("early", "late")]
            ok.append(all(x["value"] > 0 for x in d) and any(x["ci"][0] > 0 for x in d))
        verdict[lab] = "INCONCLUSIVE" if not live else ("OPEN" if any(ok) else "STAYS_GATED")
    res["verdict"] = verdict
    d_out = HERE / "diagnosis"
    (d_out / "long_context.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    fm = lambda x: f"{x['value']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"
    md = ["# Long-context check: card baselines on raw8 summaries over W bars", "",
          f"rows {len(D)}; instrument liveness (day-permuted W256 tree within 0.5 +/- 0.01): {'PASS' if live else 'FAIL'}", "",
          "| label | model | era | AUC W16 | W64 | W256 | W1024 | W256 - W64 | W64 - W16 | W1024 - W256 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for lab in labels:
        for kind in ("linear", "tree"):
            for e in ("early", "late"):
                x = res["labels"][lab][e][kind]
                md.append(f"| {lab} | {kind} | {e} | " + " | ".join(f"{x[f'W{W}']['ret_auc']['value']:.4f}" for W in ARMS)
                          + f" | {fm(x['W256_minus_W64'])} | {fm(x['W64_minus_W16'])} | {fm(x['W1024_minus_W256'])} |")
    md += ["", "Verdict (pre-registered, judged labels): " + ", ".join(f"{k} {v}" for k, v in verdict.items())]
    (d_out / "long_context.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
