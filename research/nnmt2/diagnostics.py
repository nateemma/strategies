"""041 T021 (User Story 3; DESCRIPTIVE, decides nothing): where does any NNMT2 signal-head result come from?

1. Each vx head (MT2_fNN tables, test windows): AUC of p_vxH_move against the realised vx_H (NNMT/_vx_labels on
   the 037 cache's candles, k from HEAD_SPECS), and the persistence baseline's AUC (past_ratio), per half.
2. On the 412 early width-book trades (research.new_inputs.trades), three scores with the screen metrics
   (research.nnpredict.screen.score + research.nnmt.notneutral_screen.beyond_vol) and their Spearman with ARO's
   p_buy and atr_pct_roll (Principle IX):
     signal   p_signal_buy of MT2
     logit    an out-of-fold logistic combiner of the five p_vxH_move -> label:tb_buy (expanding window over the
              folds' test windows, 48-bar purge: research/nnmt/stack_screen.py's protocol; f00 unscored)
     aro      ARO's p_buy (cs_aro's score)

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.diagnostics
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
EARLY = [f"f{i:02d}" for i in range(8)]
LATE = [f"f{i:02d}" for i in range(8, 15)]


def _auc(score, y):
    from sklearn.metrics import roc_auc_score

    score, y = np.asarray(score, float), np.asarray(y, float)
    ok = np.isfinite(score) & np.isfinite(y)
    yy = y[ok] > 0.5
    return None if yy.all() or not yy.any() else round(float(roc_auc_score(yy, score[ok])), 4)


def tables(folds) -> pd.DataFrame:
    t = pd.concat([pd.read_parquet(SIG / f"MT2_{f}.parquet").assign(fold=f) for f in folds], ignore_index=True)
    t["date"] = pd.to_datetime(t["date"], utc=True)
    return t


def head_skill(t: pd.DataFrame) -> dict:
    import _vx_labels as V
    from NNMT2Strategy import NNMT2Strategy
    from research.indicator_screen import harvest as H

    out = {}
    specs = {h: s for h, s in NNMT2Strategy.HEAD_SPECS.items() if h.startswith("vx")}
    parts = []
    for pair, g in t.groupby("pair"):
        c = H.read_cache(pair, ["high", "low", "close", "volume"])
        c["date"] = pd.to_datetime(c["date"], utc=True)
        lab = {"date": c["date"], "volume_c": c["volume"]}
        for h, s in specs.items():
            lab[f"y_{h}"] = V.vx_label(c["high"], c["low"], c["close"], s["horizon"], s["k"])
            lab[f"past_{h}"] = V.past_ratio(c["high"], c["low"], c["close"], s["horizon"])
        parts.append(g.merge(pd.DataFrame(lab), on="date", how="left"))
    x = pd.concat(parts, ignore_index=True)
    x = x[x["volume_c"] > 0]
    for h in specs:
        out[h] = {half: {"auc_head": _auc(x.loc[x["fold"].isin(fs), f"p_{h}_move"], x.loc[x["fold"].isin(fs), f"y_{h}"]),
                         "auc_persistence": _auc(x.loc[x["fold"].isin(fs), f"past_{h}"],
                                                 x.loc[x["fold"].isin(fs), f"y_{h}"])}
                  for half, fs in (("early", EARLY), ("late", LATE))}
    return out


def trade_scores(t: pd.DataFrame) -> dict:
    from research.new_inputs import trades as TR
    from research.nnmt import stack_screen as SS
    from research.nnmt.notneutral_screen import beyond_vol
    from research.nnpredict.screen import score

    tr = TR.trades()
    folds = sorted(tr["fold"].unique())
    move = [f"p_{h}_move" for h in ("vx8", "vx16", "vx48", "vx96", "vx192")]
    # MT2's own rows + the tb label (stack_screen.load_rows reads MT_LR_RI_AH; the same frame built for MT2)
    from research.indicator_screen import harvest as H

    tt = t[t["fold"].isin(folds)]
    parts = []
    for pair, g in tt.groupby("pair"):
        c = H.read_cache(pair, ["label:tb_buy"])
        c["date"] = pd.to_datetime(c["date"], utc=True)
        parts.append(g.merge(c, on="date", how="left"))
    rows = pd.concat(parts, ignore_index=True)
    oof = SS.oof_scores(rows, move, "label:tb_buy", "logit", folds)
    base = tr.assign(signal_date=pd.to_datetime(tr["signal_date"], utc=True))
    tab = rows[["fold", "pair", "date", "p_signal_buy", "atr_pct_roll"]].rename(columns={"date": "signal_date"})
    m = base.merge(tab, on=["fold", "pair", "signal_date"], how="left").merge(
        oof.rename(columns={"date": "signal_date", "score": "logit"}), on=["fold", "pair", "signal_date"], how="left")
    m["atr"] = m["atr_pct_roll"].astype(float)
    out = {}
    for name, col in (("signal", "p_signal_buy"), ("logit", "logit"), ("aro", "p_ctl")):
        for scope, frame in (("f00-f07", m), ("f01-f07", m[m["fold"] != "f00"])):
            a = frame.assign(score=frame[col].astype(float))
            r = {k: v for k, v in (score(a) | beyond_vol(a)).items() if k not in ("per_fold", "per_fold_vol")}
            ok = np.isfinite(a["score"].to_numpy(float))
            r["rho_aro"] = float(a.loc[ok, "score"].corr(a.loc[ok, "p_ctl"], method="spearman"))
            out[f"{name}/{scope}"] = r
    return out


def main(argv=None) -> int:
    t = tables(EARLY + LATE)
    res = {"label": "DESCRIPTIVE (specs/041 User Story 3): decides nothing", "vx_head_skill": head_skill(t),
           "trade_scores": trade_scores(t[t["fold"].isin(EARLY)])}
    (HERE / "diagnostics.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
