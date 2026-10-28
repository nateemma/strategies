"""040 addendum: stacked 'signal' head screen (preregistration_stack.json).

A combiner over the heads-trained model's 18 head probabilities (MT_LR_RI_AH tables), fitted out-of-fold
(expanding window over the folds' test windows, 48-bar purge) to a look-ahead label (triple barrier,
fixed % or ATR), scores the 412 early width-book trades at their signal bars. Scored with the 040
relevance metrics (research.nnpredict.screen.score) and compared with the trading head's p_buy and
ARO's p_buy on the same trades. Early half only; f00 has no prior rows and is not scored.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt.stack_screen
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]

HERE = Path(__file__).resolve().parent
SIG = STRAT / "research" / "nnnc_framework" / "signals"
MODEL = "MT_LR_RI_AH"
PURGE = 48
LABELS = {"tb": "label:tb_buy", "tbatr": "label:tbatr_buy"}


def learner(name: str):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=200, random_state=0)


def load_rows(folds: list[str]) -> pd.DataFrame:
    from research.indicator_screen import harvest as H

    t = pd.concat([pd.read_parquet(SIG / f"{MODEL}_{f}.parquet").assign(fold=f) for f in folds], ignore_index=True)
    t["date"] = pd.to_datetime(t["date"], utc=True)
    parts = []
    for pair, g in t.groupby("pair"):
        c = H.read_cache(pair, list(LABELS.values()))
        c["date"] = pd.to_datetime(c["date"], utc=True)
        parts.append(g.merge(c, on="date", how="left"))
    return pd.concat(parts, ignore_index=True)


def purged(rows: pd.DataFrame, last_fold: str) -> pd.DataFrame:
    """Drop each pair's last PURGE bars of `last_fold` (their labels look into the next window)."""
    g = rows[rows["fold"] == last_fold]
    cut = g.groupby("pair")["date"].transform(lambda d: d.sort_values().iloc[-PURGE] if len(d) >= PURGE else d.min())
    drop = g.index[g["date"] >= cut]
    return rows.drop(index=drop)


def oof_scores(rows: pd.DataFrame, feats: list[str], target: str, lname: str, folds: list[str]) -> pd.DataFrame:
    out = []
    for k in range(1, len(folds)):
        train = purged(rows[rows["fold"].isin(folds[:k])], folds[k - 1])
        train = train[(train["volume"] > 0) & train[target].notna()]
        train = train[np.isfinite(train[feats].to_numpy(float)).all(axis=1)]
        m = learner(lname).fit(train[feats].to_numpy(float), train[target].to_numpy(int))
        test = rows[rows["fold"] == folds[k]]
        x = test[feats].to_numpy(float)
        ok = np.isfinite(x).all(axis=1)
        s = np.full(len(test), np.nan)
        s[ok] = m.predict_proba(x[ok])[:, 1]
        out.append(pd.DataFrame({"fold": folds[k], "pair": test["pair"].to_numpy(), "date": test["date"].to_numpy(),
                                 "score": s}))
    return pd.concat(out, ignore_index=True)


def attach(t: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    g = t.assign(signal_date=pd.to_datetime(t["signal_date"], utc=True))
    m = g.merge(s.rename(columns={"date": "signal_date"}), on=["fold", "pair", "signal_date"], how="left")
    m.index = t.index
    return m


def main(argv=None) -> int:
    from research.new_inputs import trades as TR
    from research.nnmt import judge as J
    from research.nnpredict.screen import score

    path, pr = J._prereg("stack")
    bad = J._refused(path, {**pr, "folds": [], "arms": {}})
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    t = TR.trades()
    chk = t.attrs.get("check") or {}
    rule = pr["rule"]
    if len(t) != TR.EXPECTED_TRADES or abs(chk.get("control_at_share_gap", 0) - TR.EXPECTED_GAP) >= 1e-3:
        print("REFUSED: instrument did not reproduce", chk)
        return 2
    folds = sorted(t["fold"].unique())
    rows = load_rows(folds)
    scored = t[t["fold"] != folds[0]]

    def metrics(a: pd.DataFrame) -> dict:
        r = score(a)
        return {k: r.get(k) for k in ("trades", "covered", "gap_share50", "partial", "sign_folds", "rho_pctl", "per_fold")}

    tab = rows[["fold", "pair", "date", "p_buy"]].rename(columns={"p_buy": "score"})
    refs = {"trading_head": metrics(attach(scored, tab)),
            "aro": metrics(scored.assign(score=scored["p_ctl"]))}
    out = {"instrument": chk, "scored_folds": folds[1:], "references": refs, "candidates": {}}
    feats = pr["features"]
    for cand in pr["candidates"]:
        tgt, lname = cand.split("/")
        s = oof_scores(rows, feats, LABELS[tgt], lname, folds)
        r = metrics(attach(scored, s))
        r["pass"] = bool(r.get("gap_share50") is not None and r["gap_share50"] >= rule["min_gap_share50"]
                         and (r.get("partial") or 0) > 0 and r.get("sign_folds", 0) >= rule["min_sign_folds"]
                         and all(r["gap_share50"] > (x.get("gap_share50") or -np.inf) for x in refs.values()))
        out["candidates"][cand] = r
    (HERE / "screens_stack.json").write_text(json.dumps(out, indent=1, default=str))
    show = lambda r: {k: r.get(k) for k in ("covered", "gap_share50", "partial", "sign_folds", "rho_pctl", "pass")}  # noqa: E731
    print(json.dumps({"references": {k: show(v) for k, v in refs.items()},
                      "candidates": {k: show(v) for k, v in out["candidates"].items()}}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
