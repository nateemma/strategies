"""057 M3 verdict (preregistration_warmup.json): does a 4,096-bar inference warm-up change tgt_raw16 f08?

Reads the 057 dry-run predictions (64-bar warm-up, runs/<id>/predictions/tgt_raw16__f08.parquet) and its gap-filled
frame (train.parquet: fwd_ret, short_warmup via table.parquet); runs one strict inference pass for the WU fold class.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check.judge_warmup
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from research.atr_sizer.judge import trades
from research.model_check.core.busy import busy
from research.model_check.core.stats import Days, score_ci
from research.model_check.scaler_shift import HERE
from research.zlema_target import innov as I
from scipy.stats import spearmanr

RUN = HERE / "runs" / "nnpredict__NNP_TGT_RAW16__tgt_raw16"
OUT = HERE / "verdict_warmup.json"
TEST = "20241221-20250321"


def main() -> int:
    if busy():
        print(f"REFUSED: another heavy job is running: {busy()}")
        return 2
    from research.nnnc_framework.signals import fold_table

    p = HERE / "pred_f08_wu.parquet"
    if not p.exists():
        fold_table("NNP_TGT_RAW16_WU_f08", TEST, family="NNPredict")[["date", "pair", "predict_gain"]].to_parquet(p)
    wu = pd.read_parquet(p).rename(columns={"predict_gain": "wu"})
    base = pd.read_parquet(RUN / "table.parquet")
    base = base[base.fold_key == "tgt_raw16/f08"][["date", "pair", "pred__predict_gain", "fwd_ret", "short_warmup"]]
    for d in (wu, base):
        d["date"] = pd.to_datetime(d["date"], utc=True)
    d = base.rename(columns={"pred__predict_gain": "b64"}).merge(wu, on=["date", "pair"], how="inner")
    days = Days.of(d["date"])
    y, a, b = d["fwd_ret"].to_numpy(float), d["b64"].to_numpy(float), d["wu"].to_numpy(float)
    rc = float(spearmanr(a, b, nan_policy="omit").statistic)
    diff = score_ci(days, b, y, "rank_ic", against=(a, 0.0))
    ics = {"b64": score_ci(days, a, y, "rank_ic"), "wu": score_ci(days, b, y, "rank_ic")}
    sw = d["short_warmup"].to_numpy(bool)
    by_warm = {k: {f"short_warmup={v}": score_ci(days, np.where(sw == v, x, np.nan), y, "rank_ic") for v in (True, False)}
               for k, x in (("b64", a), ("wu", b))}
    A, B = trades("bwv_b150"), trades("bwv_wu")
    A, B = A[A.fold_id == "f08"], B[B.fold_id == "f08"]
    dd = sorted(set(A.day) | set(B.day))
    h = B.groupby("day").net5.sum().reindex(dd, fill_value=0.0).to_numpy() - \
        A.groupby("day").net5.sum().reindex(dd, fill_value=0.0).to_numpy()
    pick = np.random.default_rng(1).integers(0, len(dd), size=(2000, len(dd)))
    book_ci = I.ci(h[pick].sum(axis=1))
    conds = {"pred_rank_corr_ge_0.8": rc >= 0.8, "rank_ic_diff_ci_contains_0": diff["ci"][0] <= 0 <= diff["ci"][1],
             "book_diff_ci_contains_0": book_ci[0] <= 0 <= book_ci[1]}
    doc = {"n_bars": len(d), "pred_rank_corr": round(rc, 4), "rank_ic_fwd_ret": ics, "rank_ic_diff_wu_minus_64": diff,
           "rank_ic_by_warmup_reported": by_warm, "short_warmup_share": round(float(sw.mean()), 4),
           "first_bars_identical_share": round(float(np.isclose(a, b, atol=1e-6).mean()), 4),
           "bwv_f08": {"n": {"b64": len(A), "wu": len(B)}, "net5": {"b64": round(float(A.net5.sum()), 2),
                       "wu": round(float(B.net5.sum()), 2)}, "wu_minus_64": round(float(h.sum()), 2), "ci": book_ci},
           "conditions": conds, "verdict": "IMMATERIAL" if all(conds.values()) else "MATERIAL"}
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps(doc, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
