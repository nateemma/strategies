"""068 third window (preregistration_combo_y22.json): build the 2022 score tables, thresholds, NNNC_RS_COMBO_Y22 and
plan_rs_combo_y22.json. CPU-light; runs nothing in freqtrade.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.wsizer.combo_y22
"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd

from research.wsizer.build import HEAD, STRAT, WF

KEY = "20230102-20260907"
FIT = {"fold_id": "y22fit", "era": "early", "train_timerange": KEY, "train_start": pd.Timestamp("2023-01-02", tz="UTC"),
       "test_start": pd.Timestamp("2026-09-07", tz="UTC"), "test_end": pd.Timestamp("2026-09-07", tz="UTC")}
Y22 = (pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2023-01-01", tz="UTC"))


def range_hit_y22(ctl: pd.DataFrame):
    from research.fld import addendum_xa  # noqa: F401
    from research.fld import builtin  # noqa: F401
    from research.fld import design as DZ
    from research.fld import labels as L
    from research.fld import runner as R
    from research.fld import skill as S
    from research.wfilter.scores import LABEL, _rows_at

    lab = next(x for x in L.grid(R.prereg()["grid"]) if x.name == LABEL)
    F = DZ.future()
    dz = DZ.design("raw8_xa", FIT, F, S.PURGE, S.STRIDE)
    pi_tr, ti_tr = dz.rows("train")
    y = np.concatenate([lab.for_fold(FIT["fold_id"], F[p])[ti_tr[pi_tr == i]] for i, p in enumerate(dz.pairs)])
    k = y >= 0
    m = S._learners()["tree"]().fit(dz.matrix(pi_tr, ti_tr)[k], (y[k] == 2).astype(int))
    rows = []
    for p in dz.pairs:
        d = pd.DatetimeIndex(F[p]["date"])
        idx = np.flatnonzero((d >= Y22[0]) & (d < Y22[1]))
        rows.append(pd.DataFrame({"pair": p, "date": d[idx], "fold_id": "y22", "score": m.score(dz.X[p][idx])}))
    ppi, pti, _ = _rows_at(dz, ctl.reset_index(drop=True))
    return pd.concat(rows, ignore_index=True), float(np.median(m.score(dz.matrix(ppi, pti)))), int(len(ppi)), \
        str(max(pd.DatetimeIndex(F[p]["date"])[ti_tr[pi_tr == i]].max() for i, p in enumerate(dz.pairs)))


def gap_y22(ctl: pd.DataFrame):
    from research.wsizer.forward_combo import gap_at
    from research.xvenue.screen import PAIRS

    rows = []
    for s in PAIRS:
        d = pd.date_range(Y22[0], Y22[1], freq="15min", inclusive="left")
        g = pd.DataFrame({"pair": f"{s}/USDT", "signal": d})
        rows.append(pd.DataFrame({"pair": g.pair, "date": d, "fold_id": "y22", "score": gap_at(g)}))
    tab = pd.concat(rows, ignore_index=True).dropna(subset=["score"])
    v = gap_at(ctl.reset_index(drop=True))
    return tab, float(np.nanmedian(v)), int(np.isfinite(v).sum())


def main() -> int:
    from research.wfilter.scores import CONTROL, signal_bars

    ctl = signal_bars(CONTROL)[["pair", "signal"]]
    info, thr = {}, {}
    ra, thr["raw8_xa"], info["raw8_xa_threshold_from"], info["raw8_xa_fit_last_bar"] = range_hit_y22(ctl)
    gb, thr["cbgap"], info["cbgap_threshold_from"] = gap_y22(ctl)
    for name, tab in (("raw8_xa_y22", ra), ("cbgap_y22", gb)):
        tab["date"] = pd.to_datetime(tab["date"], utc=True).astype("datetime64[ms, UTC]")
        tab["score"] = tab["score"].astype(np.float32)
        p = WF / f"scores_{name}.feather"
        tab.reset_index(drop=True).to_feather(p)
        info[f"{name}_rows"] = int(len(tab))
        info[f"{name}_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    for name, k in (("raw8_xa_y22", "raw8_xa"), ("cbgap_y22", "cbgap")):     # judge_combo._want's per-table files
        (WF / f"thresholds_{name}.json").write_text(json.dumps({KEY: thr[k]}, indent=1) + "\n")
    (WF / "thresholds_combo_y22.json").write_text(json.dumps({"raw8_xa": {KEY: thr["raw8_xa"]},
                                                               "cbgap": {KEY: thr["cbgap"]}, "info": info}, indent=1) + "\n")
    cls = "NNNC_RS_COMBO_Y22"
    (STRAT / "NNNC" / f"{cls}.py").write_text(
        f'{HEAD}"""068 third window: the combined sizer on the 2022 quarters (research/wsizer/combo_y22.py; GENERATED, '
        'preregistration_combo_y22.json)."""\n\nimport sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n'
        "from _combo_sizer import ComboSizerMixin  # noqa: E402\nfrom NNNC_W_FREE_Y22 import NNNC_W_FREE_Y22  # noqa: E402\n\n\n"
        f"class {cls}(ComboSizerMixin, NNNC_W_FREE_Y22):\n"
        '    SCORE_SOURCE = "table"\n    SCORE_TABLE = "research/wfilter/results/scores_raw8_xa_y22.feather"\n'
        f"    SCORE_THRESHOLDS = {{{KEY!r}: {thr['raw8_xa']!r}}}\n"
        '    SCORE2_TABLE = "research/wfilter/results/scores_cbgap_y22.feather"\n'
        f"    SCORE2_THRESHOLDS = {{{KEY!r}: {thr['cbgap']!r}}}\n")
    bj = json.loads((STRAT / "NNNC" / "NNNC_W_FREE_Y22.json").read_text())
    (STRAT / "NNNC" / f"{cls}.json").write_text(json.dumps(dict(bj, strategy_name=cls), indent=4) + "\n")
    sp = json.loads((STRAT / "evaluation" / "folds" / "plan_w_free_y22_b150w.json").read_text())
    p = {k: v for k, v in sp.items() if k not in ("folds", "note", "derived_from")}
    p.update(run_id="rs_combo_y22", base_strategy=cls, derived_from="plan_w_free_y22_b150w.json",
             note="068 third window: combined sizer on the 2022 quarters (research/wsizer/preregistration_combo_y22.json)")
    p["folds"] = [dict(f, strategy_class=f"{cls}_{f['fold_id']}", arm_tag=f"rs_combo_y22_{f['fold_id']}", status="planned")
                  for f in sp["folds"]]
    (STRAT / "evaluation" / "folds" / "plan_rs_combo_y22.json").write_text(json.dumps(p, indent=1) + "\n")
    print(json.dumps(info, indent=1), "\nthresholds", thr)
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "NNNC")]
    sys.exit(main())
