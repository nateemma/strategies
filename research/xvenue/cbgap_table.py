"""065: the Coinbase-gap score table and per-fold thresholds for the 061 sizer (wsizer/preregistration_cbgap.json).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.xvenue.cbgap_table

Writes research/wfilter/results/scores_cbgap.feather (pair, date, fold_id, score) and thresholds_cbgap.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.wfilter.scores import CONTROL, E0, OUT, plan_folds, signal_bars
from research.xvenue.screen import END, PAIRS
from research.xvenue.screen_coinbase import _cb, pair_frame


def main() -> int:
    usdt = _cb("USDT-USD").close
    usdt = usdt.reindex(pd.date_range(usdt.index.min(), END, freq="15min")).ffill(limit=4)
    gap = {f"{s}/USDT": pair_frame(s, usdt).gap for s in PAIRS}
    folds = plan_folds(CONTROL)
    ctl = signal_bars(CONTROL)
    e0 = signal_bars(E0)
    prev = e0[e0["fold_id"] == max(e0["fold_id"])]
    rows, thr, info = [], {}, {}
    for f in folds:
        for p, g in gap.items():
            w = g[(g.index >= f["test_start"]) & (g.index < f["test_end"])]
            rows.append(pd.DataFrame({"pair": p, "date": w.index, "fold_id": f["fold_id"],
                                      "score": w.to_numpy(np.float32)}).dropna(subset=["score"]))
        v = np.array([gap[p].get(d, np.nan) if p in gap else np.nan for p, d in zip(prev.pair, prev.signal)], float)
        thr[f["train_timerange"]] = float(np.nanmedian(v))
        info[f["fold_id"]] = {"threshold_bp": round(thr[f["train_timerange"]] * 1e4, 2), "from": int(np.isfinite(v).sum()),
                              "of": int(len(v))}
        prev = ctl[ctl["fold_id"] == f["fold_id"]]
    tab = pd.concat(rows, ignore_index=True)
    tab["date"] = pd.to_datetime(tab["date"], utc=True).astype("datetime64[ms, UTC]")
    tab.to_feather(OUT / "scores_cbgap.feather")
    (OUT / "thresholds_cbgap.json").write_text(json.dumps(thr, indent=1) + "\n")
    s = ctl.merge(tab, left_on=["pair", "signal"], right_on=["pair", "date"], how="left")
    print(json.dumps(info))
    print(f"control entries {len(ctl)}, with score {s.score.notna().mean():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
