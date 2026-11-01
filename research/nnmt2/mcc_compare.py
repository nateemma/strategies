"""041 follow-up (DESCRIPTIVE): is the NNMT2 signal head's low validation MCC (~0.19 on f00) the triple-barrier
label's ceiling? Compares it with 034's ARO-architecture model trained directly on the same label
(NNNC_LS_TB_ES_fNN: LSTM_RAW, TB buy +2% before -5%, sell -2% before +5%) on IDENTICAL rows:

  rows   each pair's validation tail of the fold's training window (the strategies' own TRAIN_DATA_SPLIT 0.8 split,
         research/head_sizer/signals.tails), volume > 0, the last 48 bars before the test start excluded
  label  NNMT2Strategy.signal_labels on the raw closes (034's definition; sell wins)
  score  argmax of each model's sell/hold/buy probabilities (fold_table, one pass from the training-window start)
  metric MCC (sklearn), plus per-class recall and the buy-class AUC

Fit metrics decide nothing here (constitution III): this only says whether the label or NNMT2 limits the head.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.mcc_compare --fold f00
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNMT")]
HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    from sklearn.metrics import matthews_corrcoef, recall_score, roc_auc_score

    from NNMT2Strategy import NNMT2Strategy
    from research.head_sizer import signals as HS
    from research.indicator_screen import harvest as H
    from research.nnnc_framework.signals import fold_table

    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="f00")
    a = ap.parse_args(argv)
    HS._no_transition()  # post-model only; probabilities do not depend on it
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    fold, ts = HS.tails(a.fold, pairs)
    tr = f"{fold.train_start:%Y%m%d}-{fold.start:%Y%m%d}"
    models = {"nnmt2_signal": (f"MT2_{a.fold}", "NNMT", ("p_signal_sell", "p_signal_hold", "p_signal_buy")),
              "ls_tb": (f"NNNC_LS_TB_ES_{a.fold}", "NNNC", ("p_sell", "p_hold", "p_buy"))}
    s2 = NNMT2Strategy.__new__(NNMT2Strategy)
    lab = {}
    for p in pairs:
        c = H.read_cache(p, ["close", "volume"])
        c["date"] = pd.to_datetime(c["date"], utc=True)
        c = c[(c["date"] >= fold.train_start) & (c["date"] < fold.start)].reset_index(drop=True)
        if c.empty or p not in ts:
            continue
        y = s2.signal_labels(c[["close"]])
        keep = (c["date"] >= ts[p]) & (c["volume"] > 0) & (np.arange(len(c)) < len(c) - 48)
        lab[p] = pd.DataFrame({"pair": p, "date": c["date"][keep], "y": y[keep.to_numpy()]})
    labels = pd.concat(lab.values(), ignore_index=True)
    out = {"fold": a.fold, "rows": len(labels), "label_shares": {k: round(float(np.mean(labels["y"] == v)), 4)
                                                                  for k, v in (("sell", 0), ("hold", 1), ("buy", 2))},
           "label": "DESCRIPTIVE: fit metrics decide nothing", "models": {}}
    for name, (cls, fam, cols) in models.items():
        t = fold_table(cls, tr, fam)
        t["date"] = pd.to_datetime(t["date"], utc=True)
        m = labels.merge(t[["pair", "date", *cols]], on=["pair", "date"], how="inner").dropna(subset=list(cols))
        pr = m[list(cols)].to_numpy(float)
        yhat, y = pr.argmax(axis=1), m["y"].to_numpy()
        out["models"][name] = {"class": cls, "rows": len(m), "mcc": round(float(matthews_corrcoef(y, yhat)), 4),
                               "recall": dict(zip(("sell", "hold", "buy"),
                                                  np.round(recall_score(y, yhat, labels=[0, 1, 2], average=None,
                                                                        zero_division=0), 4).tolist())),
                               "pred_shares": {k: round(float(np.mean(yhat == v)), 4)
                                               for k, v in (("sell", 0), ("hold", 1), ("buy", 2))},
                               "buy_auc": round(float(roc_auc_score(y == 2, pr[:, 2])), 4)}
        print(name, json.dumps(out["models"][name]), flush=True)
    (HERE / f"mcc_compare_{a.fold}.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
