"""041 follow-up screen (research/nnmt2/preregistration_readout.json): direction-only and two-stage readouts of MT2B's
signal head, scored on the early width-book trades f01-f07. No training.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.readout_screen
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
SIG = STRAT / "research" / "nnnc_framework" / "signals"
TARGET = "label:tbatr_buy"
DIR_FEATS = ["p_vx8_move", "p_vx16_move", "p_vx48_move", "p_vx96_move", "p_vx192_move",
             "p_signal_sell", "p_signal_hold", "p_signal_buy", "p_trading_trade"]


def readouts(t: pd.DataFrame) -> dict[str, pd.Series]:
    pb, ps = t["p_signal_buy"].astype(float), t["p_signal_sell"].astype(float)
    cond = pb / (pb + ps).where(pb + ps > 0)
    return {"diff": pb - ps, "cond": cond,
            "vx48x": t["p_vx48_move"] * (2 * cond - 1), "vx192x": t["p_vx192_move"] * (2 * cond - 1)}


def main(argv=None) -> int:
    from research.indicator_screen import harvest as H
    from research.new_inputs import trades as TR
    from research.nnmt import stack_screen as SS
    from research.nnmt.notneutral_screen import beyond_vol
    from research.nnpredict.screen import score

    pr = json.loads((HERE / "preregistration_readout.json").read_text())
    tr = TR.trades()
    chk = tr.attrs.get("check") or {}
    if len(tr) != TR.EXPECTED_TRADES or abs(chk.get("control_at_share_gap", 0) - TR.EXPECTED_GAP) >= 1e-3:
        print("REFUSED: instrument did not reproduce", chk)
        return 2
    folds = sorted(tr["fold"].unique())
    t = pd.concat([pd.read_parquet(SIG / f"MT2B_{f}.parquet").assign(fold=f) for f in folds], ignore_index=True)
    t["date"] = pd.to_datetime(t["date"], utc=True)
    parts = []
    for pair, g in t.groupby("pair"):
        c = H.read_cache(pair, [TARGET])
        c["date"] = pd.to_datetime(c["date"], utc=True)
        parts.append(g.merge(c, on="date", how="left"))
    rows = pd.concat(parts, ignore_index=True)
    for k, v in readouts(rows).items():
        rows[f"r_{k}"] = v.to_numpy()

    base = tr.assign(signal_date=pd.to_datetime(tr["signal_date"], utc=True))
    keep = ["fold", "pair", "date", "atr_pct_roll"] + [f"r_{k}" for k in readouts(rows.head(1))]
    base = base.merge(rows[keep].rename(columns={"date": "signal_date"}), on=["fold", "pair", "signal_date"], how="left")
    base["atr"] = base["atr_pct_roll"].astype(float)
    scored = base[base["fold"] != folds[0]]

    def metrics(a):
        r = {k: v for k, v in (score(a) | beyond_vol(a)).items() if k not in ("per_fold", "per_fold_vol")}
        ok = np.isfinite(a["score"].to_numpy(float))
        r["n_scored"] = int(ok.sum())
        r["rho_aro"] = float(a.loc[ok, "score"].corr(a.loc[ok, "p_ctl"], method="spearman"))
        r["rho_atr"] = float(a.loc[ok, "score"].corr(a.loc[ok, "atr"], method="spearman"))
        return r

    out = {"model_tables": pr["model_tables"], "references": {}, "candidates": {}}
    out["references"]["aro"] = metrics(scored.assign(score=scored["p_ctl"].astype(float)))
    cands = {k: scored.assign(score=scored[f"r_{k}"].astype(float)) for k in ("diff", "cond", "vx48x", "vx192x")}
    for lname in ("logit", "hgb"):
        oof = SS.oof_scores(rows, DIR_FEATS, TARGET, lname, folds)
        cands[f"dir/{lname}"] = scored.merge(oof.rename(columns={"date": "signal_date"}),
                                             on=["fold", "pair", "signal_date"], how="left")
    out["references"]["diff"] = metrics(cands["diff"])
    rule = lambda r: bool(r["gap_share50"] >= 0.05 and r["partial"] > 0 and r["sign_folds"] >= 5
                          and all(r["gap_share50"] > v["gap_share50"] for v in out["references"].values()))
    for k, a in cands.items():
        r = metrics(a)
        r["pass"] = rule(r) if k != "diff" else None
        out["candidates"][k] = r
        print(k, json.dumps({m: round(v, 4) if isinstance(v, float) else v for m, v in r.items()}), flush=True)
    out["verdict"] = [k for k, v in out["candidates"].items() if v["pass"]] or "no candidate passes"
    (HERE / "screen_readout.json").write_text(json.dumps(out, indent=1, default=str))
    print("aro", json.dumps({m: round(out["references"]["aro"][m], 4) for m in ("gap_share50", "partial", "sign_folds")}))
    print("verdict", out["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
