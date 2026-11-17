"""057 M2 verdict (preregistration_scaler.json): does a per-fold main scaler change tgt_raw16 f08?

Writes the two models' f08 test-window predictions (one strict inference pass each, research/nnnc_framework/signals
.fold_table; heavy: run alone), then scores them. Own target = NNP_TGT_RAW16.get_training_labels on the
DataframePopulator MINIMAL frame (reported only).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check.judge_scaler
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from research.atr_sizer.judge import trades
from research.burst_sizer.run import busy
from research.model_check.scaler_shift import DATA, HERE, STRAT
from research.zlema_oracle import zo
from research.zlema_target import innov as I
from research.zlema_target.build import FOLDS

OUT = HERE / "verdict_scaler.json"
TEST = "20241221-20250321"
MODELS = {"global": "NNP_TGT_RAW16_f08", "fold": "NNP_TGT_RAW16_FS08_f08"}
H = 16


def predictions() -> pd.DataFrame:
    from research.nnnc_framework.signals import fold_table

    out = None
    for k, cls in MODELS.items():
        p = HERE / f"pred_f08_{k}.parquet"
        if not p.exists():
            fold_table(cls, TEST, family="NNPredict")[["date", "pair", "predict_gain"]].to_parquet(p)
        t = pd.read_parquet(p).rename(columns={"predict_gain": k})
        out = t if out is None else out.merge(t, on=["date", "pair"])
    return out


def outcomes(pairs) -> pd.DataFrame:
    sys.path[:0] = [str(STRAT), str(STRAT / "NNPredict")]
    from NNP_TGT_RAW16 import NNP_TGT_RAW16 as C
    from utils.DataframePopulator import DataframePopulator, DatasetType

    s = C.__new__(C)
    s.dbg_verbose, s.dbg_curr_df = False, None
    rows = []
    for pair in pairs:
        df = pd.read_feather(DATA / f"{pair.replace('/', '_')}-15m.feather")
        o, c = df["open"].to_numpy(float), df["close"].to_numpy(float)
        fwd = np.full(len(df), np.nan)
        fwd[:-H] = np.log(c[H:] / o[1:len(df) - H + 1])
        try:
            lab = s.get_training_labels(DataframePopulator().add_indicators(df.copy(), dataset_type=DatasetType.MINIMAL))
        except Exception as e:  # noqa: BLE001 -- reported, not judged
            print("own target unavailable:", e)
            lab = np.full(len(df), np.nan)
        rows.append(pd.DataFrame({"date": df["date"], "pair": pair, "fwd_ret": fwd, "own": np.asarray(lab, float)}))
    return pd.concat(rows, ignore_index=True)


def ic(x: pd.DataFrame, col: str, y: str) -> float:
    m = x[[col, y]].dropna()
    return float(spearmanr(m[col], m[y]).statistic)


def day_ci(d: pd.DataFrame, fn) -> tuple[float, list]:
    days = np.array(sorted(d.day.unique()))
    groups = {k: g for k, g in d.groupby("day")}
    pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
    draws = [fn(pd.concat([groups[days[i]] for i in row], ignore_index=True)) for row in pick]
    return fn(d), I.ci(np.array(draws))


def main() -> int:
    if busy():
        print(f"REFUSED: another heavy job is running: {busy()}")
        return 2
    d = predictions()
    d["date"] = pd.to_datetime(d["date"], utc=True)
    o = outcomes(sorted(d.pair.unique()))
    o["date"] = pd.to_datetime(o["date"], utc=True)
    d = d.merge(o, on=["date", "pair"], how="left")
    d["day"] = d.date.dt.floor("D")
    rc = float(spearmanr(d["global"], d["fold"]).statistic)
    diff, diff_ci = day_ci(d, lambda x: ic(x, "fold", "fwd_ret") - ic(x, "global", "fwd_ret"))
    a, b = trades("bwv_b150"), trades("bwv_fs08")
    a, b = a[a.fold_id == "f08"], b[b.fold_id == "f08"]
    days = sorted(set(a.day) | set(b.day))
    h = b.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() - \
        a.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy()
    pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
    book_ci = I.ci(h[pick].sum(axis=1))
    ctl = {k: zo._trades(json.loads((FOLDS / f"plan_{r}.json").read_text())) for k, r in
           (("global", "tgt_raw16"), ("fold", "tgt_raw16_fs08"))}
    ctl = {k: v[v.fold_id == "f08"] for k, v in ctl.items()}
    same = len(a) == len(b) and bool((a[["pair", "open_date", "close_date"]].astype(str).to_numpy() ==
                                      b[["pair", "open_date", "close_date"]].astype(str).to_numpy()).all())
    conds = {"pred_rank_corr_ge_0.8": rc >= 0.8, "rank_ic_diff_ci_contains_0": diff_ci[0] <= 0 <= diff_ci[1],
             "book_diff_ci_contains_0": book_ci[0] <= 0 <= book_ci[1]}
    doc = {"n_bars": len(d), "pred_rank_corr": round(rc, 4),
           "pred_sd": {k: round(float(d[k].std()), 6) for k in MODELS},
           "rank_ic_fwd_ret": {k: round(ic(d, k, "fwd_ret"), 5) for k in MODELS},
           "rank_ic_diff_fold_minus_global": round(diff, 5), "rank_ic_diff_ci": diff_ci,
           "rank_ic_own_target_reported": {k: round(ic(d, k, "own"), 5) for k in MODELS},
           "bwv_f08": {"n": {"global": len(a), "fold": len(b)}, "net5": {"global": round(float(a.net5.sum()), 2),
                       "fold": round(float(b.net5.sum()), 2)}, "fold_minus_global": round(float(h.sum()), 2),
                       "ci": book_ci, "identical_trades": same},
           "stake900_control_f08_reported": {k: {"n": len(v), "profit_abs": round(float(v.profit_abs.astype(float).sum()), 2)}
                                             for k, v in ctl.items()},
           "conditions": conds, "verdict": "IMMATERIAL" if all(conds.values()) else "MATERIAL"}
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps(doc, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
