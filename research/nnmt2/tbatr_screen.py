"""041 follow-up screen (research/nnmt2/preregistration_tbatr.json): an out-of-fold combiner over NNMT2's vx heads
(and signal head) fitted to label:tbatr_buy, scored on the 412 early width-book trades. No training.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.tbatr_screen
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNMT")]
HERE = Path(__file__).resolve().parent
TARGET = "label:tbatr_buy"


def main(argv=None) -> int:
    from research.indicator_screen import harvest as H
    from research.new_inputs import trades as TR
    from research.nnmt import stack_screen as SS
    from research.nnmt.notneutral_screen import beyond_vol
    from research.nnmt2.diagnostics import tables
    from research.nnpredict.screen import score

    pr = json.loads((HERE / "preregistration_tbatr.json").read_text())
    tr = TR.trades()
    chk = tr.attrs.get("check") or {}
    if len(tr) != TR.EXPECTED_TRADES or abs(chk.get("control_at_share_gap", 0) - TR.EXPECTED_GAP) >= 1e-3:
        print("REFUSED: instrument did not reproduce", chk)
        return 2
    folds = sorted(tr["fold"].unique())
    t = tables(folds)
    parts = []
    for pair, g in t.groupby("pair"):
        c = H.read_cache(pair, [TARGET])
        c["date"] = pd.to_datetime(c["date"], utc=True)
        parts.append(g.merge(c, on="date", how="left"))
    rows = pd.concat(parts, ignore_index=True)
    base = tr.assign(signal_date=pd.to_datetime(tr["signal_date"], utc=True))
    base = base.merge(rows[["fold", "pair", "date", "atr_pct_roll"]].rename(columns={"date": "signal_date"}),
                      on=["fold", "pair", "signal_date"], how="left")
    base["atr"] = base["atr_pct_roll"].astype(float)
    scored = base[base["fold"] != folds[0]]

    def metrics(col_frame):
        a = col_frame
        r = {k: v for k, v in (score(a) | beyond_vol(a)).items() if k not in ("per_fold", "per_fold_vol")}
        ok = np.isfinite(a["score"].to_numpy(float))
        r["rho_aro"] = float(a.loc[ok, "score"].corr(a.loc[ok, "p_ctl"], method="spearman"))
        r["rho_atr"] = float(a.loc[ok, "score"].corr(a.loc[ok, "atr"], method="spearman"))
        return r

    out = {"label": pr["label"], "target": TARGET,
           "fit_rows_target_share": round(float(rows.loc[rows["volume"] > 0, TARGET].mean()), 4),
           "references": {}, "candidates": {}}
    refs = {"aro": scored.assign(score=scored["p_ctl"].astype(float)),
            "signal_head": scored.merge(rows[["fold", "pair", "date", "p_signal_buy"]].rename(columns={"date": "signal_date"}),
                                        on=["fold", "pair", "signal_date"], how="left")}
    refs["signal_head"]["score"] = refs["signal_head"]["p_signal_buy"].astype(float)
    for k, a in refs.items():
        out["references"][k] = metrics(a)
    rule = pr["rule"]
    for fs, feats in pr["feature_sets"].items():
        for lname in ("logit", "hgb"):
            oof = SS.oof_scores(rows, feats, TARGET, lname, folds)
            m = scored.merge(oof.rename(columns={"date": "signal_date"}), on=["fold", "pair", "signal_date"], how="left")
            r = metrics(m)
            r["pass"] = bool(r["gap_share50"] >= 0.05 and r["partial"] > 0 and r["sign_folds"] >= 5
                             and all(r["gap_share50"] > v["gap_share50"] for v in out["references"].values()))
            out["candidates"][f"{fs}/{lname}"] = r
            print(f"{fs}/{lname}", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}),
                  flush=True)
    out["verdict"] = [k for k, v in out["candidates"].items() if v["pass"]] or "no candidate passes"
    (HERE / "screen_tbatr.json").write_text(json.dumps(out, indent=1, default=str))
    print("references", json.dumps({k: {m: round(v[m], 4) for m in ("gap_share50", "partial", "partial_vol")}
                                    for k, v in out["references"].items()}))
    print("verdict", out["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
