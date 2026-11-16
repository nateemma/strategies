"""056b (filter_prereg.json): tgt_zl24_16's prediction as a trade filter on the tgt_raw16 book, vs random drops.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.zlema_target.filter
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd

from research.zlema_oracle import zo
from research.zlema_target.build import FOLDS, HERE
from research.zlema_target.diag import PREDS

PREREG = HERE / "filter_prereg.json"
OUT = HERE / "filter_verdict.json"
DRAWS, SEED = 10_000, 1


def registered() -> None:
    ts = subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(PREREG)], cwd=zo.STRAT,
                        capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", str(PREREG)], cwd=zo.STRAT,
                           capture_output=True, text=True).stdout.strip()
    if not ts or dirty:
        raise SystemExit("REFUSED: filter_prereg.json is not committed and clean")


def table(rid: str) -> pd.DataFrame:
    rows = []
    for p in sorted(PREDS.glob(f"{rid}_f*.parquet")):
        d = pd.read_parquet(p, columns=["date", "pair", "predict_gain"])
        d["fold_id"] = p.stem.rsplit("_", 1)[1]
        rows.append(d)
    t = pd.concat(rows, ignore_index=True)
    t["date"] = pd.to_datetime(t["date"], utc=True)
    t = t.sort_values(["pair", "date"])
    t["above_mean"] = t["predict_gain"] - t.groupby(["pair", "fold_id"])["predict_gain"].transform(
        lambda s: s.rolling(200, min_periods=16).mean())
    return t


def net(t: pd.DataFrame, bps: float) -> np.ndarray:
    return (t.profit_abs.astype(float) - t.stake_amount.astype(float) * 2 * bps / 1e4).to_numpy()


def judge(tr: pd.DataFrame, keep: np.ndarray, rng) -> dict:
    out = {}
    for era in ("early", "late"):
        m = (tr.era == era).to_numpy()
        e, k = tr[m], keep[m]
        n5, n15 = net(e, 5), net(e, 15)
        f5 = float(n5[k].sum())
        # random: same kept count per fold
        folds = e.fold_id.to_numpy()
        sims = np.zeros(DRAWS)
        for f in np.unique(folds):
            idx = np.flatnonzero(folds == f)
            kk = int(k[idx].sum())
            if kk == 0:
                continue
            vals = n5[idx]
            r = rng.random((DRAWS, len(idx))).argsort(axis=1)[:, :kk]
            sims += vals[r].sum(axis=1)
        out[era] = {"n": int(len(e)), "kept": int(k.sum()), "keep_share": round(float(k.mean()), 4),
                    "net5_all": round(float(n5.sum()), 2), "net5_kept": round(f5, 2),
                    "net15_all": round(float(n15.sum()), 2), "net15_kept": round(float(n15[k].sum()), 2),
                    "per_trade_net5_kept": round(float(n5[k].mean()), 4) if k.any() else None,
                    "per_trade_net5_dropped": round(float(n5[~k].mean()), 4) if (~k).any() else None,
                    "random_net5_mean": round(float(sims.mean()), 2),
                    "random_p": round(float((sims >= f5).mean()), 4)}
    return out


def main() -> int:
    registered()
    tr = zo._trades(json.loads((FOLDS / "plan_tgt_raw16.json").read_text()))
    tr["sig"] = pd.to_datetime(tr.open_date, utc=True) - pd.Timedelta(minutes=15)
    rng = np.random.default_rng(SEED)
    doc = {}
    for name, rid, col in (("zl24_pos", "tgt_zl24_16", "predict_gain"),
                           ("zl12_pos", "tgt_zl12_16", "predict_gain"),
                           ("zl24_above_mean", "tgt_zl24_16", "above_mean")):
        p = table(rid)[["pair", "date", "fold_id", col]].rename(columns={"date": "sig", col: "score"})
        d = tr.merge(p, on=["pair", "sig", "fold_id"], how="left")
        assert len(d) == len(tr)
        keep = (d["score"].isna() | (d["score"] > 0)).to_numpy()
        doc[name] = {"missing_pred": int(d["score"].isna().sum()), **judge(d, keep, rng)}
    r = doc["zl24_pos"]
    ok = all(r[e]["net5_kept"] > 0 and r[e]["net5_kept"] > r[e]["net5_all"] and r[e]["random_p"] < 0.05
             for e in ("early", "late"))
    doc["verdict"] = {"zl24_pos": "PASS" if ok else "FAIL", "judged": "zl24_pos only; the others are descriptive"}
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
