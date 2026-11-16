"""056f (sizer_prereg.json): the 056e R model's probability as a capital-neutral stake sizer on the tgt_raw16 book.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.zlema_target.sizer
"""
from __future__ import annotations

import json
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from research.zlema_oracle import predict as P
from research.zlema_oracle import zo
from research.zlema_target import innov as I
from research.zlema_target import xasset as X
from research.zlema_target.build import FOLDS, HERE

PREREG = HERE / "sizer_prereg.json"
OUT = HERE / "sizer_verdict.json"
NAME, DRAWS = "raw_h16", 10_000


def frame() -> pd.DataFrame:
    pairs = sorted({p.stem.split("__")[0] for p in P.SINK.glob("NNP_ZL_raw_h16_f*/*.feather")})
    if sorted(p.split("_")[0] for p in pairs) != sorted(X.BOOK):
        raise SystemExit(f"REFUSED: book pairs {pairs} differ from the registered universe")
    pf = {p: P.pair_frame(p) for p in pairs}
    prices = {p: pd.read_feather(P.DATA / f"{p}-15m.feather").sort_values("date").reset_index(drop=True)["close"]
              .astype(float) for p in pairs}
    mk = X.market()
    mk["btc_atr_rel"] = mk["btc_atr_pct"] / mk["btc_atr_pct"].rolling(2880, min_periods=960).median()
    d = I.frame(pf, prices).merge(mk, on="date", how="left")
    parts = []   # every bar of every pair (amendment 1): trades are scored on their own signal bar
    for pair in pairs:
        f = pf[pair].copy()
        f[f"P_{NAME}"] = I.weighted(prices[pair], I.weights(NAME), -I.H).to_numpy()
        parts.append(f.assign(pair=pair.replace("_", "/")))
    full = pd.concat(parts, ignore_index=True).merge(mk, on="date", how="left")
    for x in (d, full):
        for k in (4, 16, 48):
            x[f"rel_ret_{k}"] = x[f"ret_{k}"] - x[f"mkt_ret_{k}"]
    return d, full


def scores(d: pd.DataFrame, q: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Fit on candidate bars d (as 056e); score rows q (trade signal bars, with fold_id)."""
    feats = [("btc_atr_rel" if c == "btc_atr_pct" else c) for c in P.FEATS + X.ADDED]
    prob, thr = pd.Series(np.nan, index=q.index), {}
    purge = pd.Timedelta(minutes=15 * I.H)
    Xf = d.assign(persist=d[f"P_{NAME}"])[feats]
    Xq = q.assign(persist=q[f"P_{NAME}"])[feats]
    y = (d[f"T_{NAME}"] > 0).astype(int).to_numpy()
    for fid, (a, _) in P.windows("nnp").items():
        te, tr = (q["fold_id"] == fid).to_numpy(), (d["date"] < a - purge).to_numpy()
        if not te.any() or len(np.unique(y[tr])) < 2:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = P.model().fit(Xf[tr], y[tr])
        prob[te] = m.predict_proba(Xq[te])[:, 1]
        thr[fid] = float(np.median(m.predict_proba(Xf[tr])[:, 1]))
    return prob, thr


def weights(hi: np.ndarray) -> np.ndarray:
    w = np.where(hi, 1.5, 0.5)
    return w * len(w) / w.sum()


def main() -> int:
    if not subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(PREREG)], cwd=zo.STRAT, capture_output=True,
                          text=True).stdout.strip() or subprocess.run(
            ["git", "status", "--porcelain", "--", str(PREREG)], cwd=zo.STRAT, capture_output=True,
            text=True).stdout.strip():
        raise SystemExit("REFUSED: sizer_prereg.json is not committed and clean")
    d, full = frame()
    tr = zo._trades(json.loads((FOLDS / "plan_tgt_raw16.json").read_text()))
    tr = tr[tr.fold_id != "f00"].reset_index(drop=True)
    tr["sig"] = pd.to_datetime(tr.open_date, utc=True) - pd.Timedelta(minutes=15)
    t = tr.merge(full.rename(columns={"date": "sig"}), on=["pair", "sig"], how="left")
    assert len(t) == len(tr)
    t["score"], thr = scores(d, t)
    t["thr"] = t["fold_id"].map(thr)
    t["hi"] = t["score"] > t["thr"]          # unscored -> not hi; handled below with weight 1
    rng = np.random.default_rng(1)
    doc, refused = {"thresholds": {k: round(v, 4) for k, v in thr.items()}}, []
    for era in ("early", "late"):
        e = t[t.era == era].reset_index(drop=True)
        n5 = (e.profit_abs.astype(float) - e.stake_amount.astype(float) * 2 * 5 / 1e4).to_numpy()
        n15 = (e.profit_abs.astype(float) - e.stake_amount.astype(float) * 2 * 15 / 1e4).to_numpy()
        scored = e["score"].notna().to_numpy()
        if (~scored).mean() > 0.05:
            refused.append(era)
        w = np.ones(len(e))
        sims = np.zeros(DRAWS)
        per_fold = {}
        for f in e.fold_id.unique():
            idx = np.flatnonzero((e.fold_id == f).to_numpy() & scored)
            if len(idx) == 0:
                continue
            hi = e.loc[idx, "hi"].to_numpy(bool)
            w[idx] = weights(hi)
            k = int(hi.sum())
            per_fold[f] = round(float(((w[idx] - 1) * n5[idx]).sum()), 2)
            if 0 < k < len(idx):
                r = rng.random((DRAWS, len(idx))).argsort(axis=1) < k   # random k positions per draw
                wr = np.where(r, 1.5, 0.5)
                wr = wr * len(idx) / wr.sum(axis=1, keepdims=True)
                sims += (wr * n5[idx]).sum(axis=1)
            else:
                sims += (w[idx] * n5[idx]).sum()
        unsc = np.flatnonzero(~scored)
        sims += n5[unsc].sum()
        sized5, sized15 = float((w * n5).sum()), float((w * n15).sum())
        hi = e["hi"].to_numpy(bool) & scored
        lo = ~e["hi"].to_numpy(bool) & scored
        rho = spearmanr(e.loc[scored, "score"], n5[scored]).statistic
        doc[era] = {"n": int(len(e)), "unscored": int((~scored).sum()), "hi_share": round(float(hi[scored].mean()), 4),
                    "unsized_net5": round(float(n5.sum()), 2), "sized_net5": round(sized5, 2),
                    "unsized_net15": round(float(n15.sum()), 2), "sized_net15": round(sized15, 2),
                    "per_trade_net5_hi": round(float(n5[hi].mean()), 4), "per_trade_net5_lo": round(float(n5[lo].mean()), 4),
                    "spearman_score_net5": round(float(rho), 4),
                    "random_mean_net5": round(float(sims.mean()), 2), "random_p": round(float((sims >= sized5).mean()), 4),
                    "per_fold_sized_minus_unsized_net5": per_fold}
        print(era, json.dumps(doc[era]), flush=True)
    doc["verdict"] = "REFUSED_UNSCORED" if refused else (
        "PASS" if all(doc[e]["sized_net5"] > doc[e]["unsized_net5"] and doc[e]["random_p"] < 0.05
                      for e in ("early", "late")) else "FAIL")
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print("verdict", doc["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
