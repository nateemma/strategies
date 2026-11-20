"""059 achievable skill (FR-013-014, research R5): linear + tree per label x input set on the screen folds of one era;
own AUC (class 2 vs rest) with day-block draws, return AUC, top-decile net, and the learner-score width-book filter
value for volatility labels. Results per (set, label, era) in results/skill/<era>/<set>/<label>.json + draws .npy."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from research.fld import design as DZ
from research.fld import runner as R

PURGE, STRIDE = 96, 4


def _learners():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import RobustScaler

    class Linear:
        def fit(self, X, y):
            self.sc = RobustScaler().fit(np.nan_to_num(X))
            self.m = LogisticRegression(C=1.0, max_iter=300).fit(self._z(X), y)
            return self

        def _z(self, X):
            return np.clip(np.nan_to_num(self.sc.transform(np.nan_to_num(X)), nan=0.0), -10, 10)

        def score(self, X):
            return self.m.predict_proba(self._z(X))[:, 1]

    class Tree:
        def fit(self, X, y):
            self.m = HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=0.05,
                                                    random_state=1).fit(X, y)
            return self

        def score(self, X):
            return self.m.predict_proba(X)[:, 1]

    return {"linear": Linear, "tree": Tree}


def auc_with_draws(days, score: np.ndarray, y: np.ndarray) -> tuple[dict, np.ndarray]:
    """AUC point, CI and the 2,000 day-block draws (057 stats internals)."""
    from research.model_check.core.stats import Metric, ci

    ok = np.isfinite(score) & np.isfinite(y)
    n = int(ok.sum())
    if n < 3 or len(np.unique(y[ok])) < 2:
        return {"value": float("nan"), "ci": [float("nan")] * 2, "n_bars": n}, np.full(days.W.shape[0], np.nan)
    m = Metric("auc")
    d = days.subset(ok)
    s = d.sums(m.stats(score[ok], y[ok]))
    full, draws = m.agg(s.sum(axis=0), n), m.agg(d.W @ s, n)
    return {"value": round(float(full), 5), "ci": ci(draws), "n_bars": n, "positives": int((y[ok] > 0).sum())}, draws


def width_trades() -> pd.DataFrame:
    from research.burst_sizer.instrument import trades

    t = trades("w_free")
    t["signal"] = pd.to_datetime(t["open_date"], utc=True) - R.BAR
    return t[["fold_id", "pair", "signal", "profit_ratio"]]


def filter_value(tr: pd.DataFrame, score_at: np.ndarray) -> dict:
    """width-book filter: keep the top half (per fold) by score; value = kept mean - all mean (bp), day-block CI."""
    from research.model_check.core.stats import ci

    ok = np.isfinite(score_at)
    t = tr[ok].reset_index(drop=True).copy()
    t["s"] = score_at[ok]
    if len(t) < 20:
        return {"value": float("nan"), "ci": [float("nan")] * 2, "trades": int(len(t))}
    keep = t.groupby("fold_id")["s"].transform(lambda s: s >= s.median()).to_numpy(float)
    pr = 1e4 * t["profit_ratio"].to_numpy(float)
    from research.model_check.core.stats import Days

    dd = Days.of(t["signal"])
    S = dd.sums(np.column_stack([keep * pr, keep, pr, np.ones(len(pr))]))
    tot = S.sum(axis=0)
    D = dd.W @ S
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = D[:, 0] / D[:, 1] - D[:, 2] / D[:, 3]
    return {"value": round(float(tot[0] / tot[1] - tot[2] / tot[3]), 3), "ci": ci(draws), "trades": int(len(t))}


def out_path(era: str, set_name: str, label: str, mask_set: str | None = None):
    d = set_name if mask_set is None else f"{set_name}@{mask_set}"
    return R.RESULTS / "skill" / era / d / f"{label}.json"


# ------------------------------------------------------------------ amendment 4: count-based coverage
def _train_bars(set_name: str | None, fold: dict) -> int:
    """live (volume > 0) training bars of the fold, all pairs; with a set, only those where it has any base value."""
    from research.fld import inputs as I

    n = 0
    for pair in R.pairs():
        px = R.ohlcv(pair)
        d = px["date"]
        tr = (px["volume"].to_numpy(float) > 0) & (d >= fold["train_start"]).to_numpy() & (d < fold["test_start"]).to_numpy()
        if set_name is not None:
            b = I.base(set_name, pair)
            assert len(b) == len(px)
            tr &= b.drop(columns="date").notna().any(axis=1).to_numpy()
        n += int(tr.sum())
    return n


def count_floor() -> int:
    """half the smallest full early training set of the study (the f02 window, every pair)."""
    return min(_train_bars(None, f) for f in R.folds() if f["era"] == "early") // 2


def count_coverage(set_name: str, fold_id: str) -> dict:
    """covered iff >= 80% of the fold's test bars have a value (the share rule) and the training bars that have a
    value number at least count_floor()."""
    from research.fld import inputs as I

    f = next(x for x in R.folds() if x["fold_id"] == fold_id)
    c = I.coverage(set_name, f)
    k, floor = _train_bars(set_name, f), count_floor()
    return {"train_bars": k, "count_floor": floor, "covered": bool(c["test_share"] >= 0.8 and k >= floor)}


def count_rule_set(set_name: str) -> bool:
    """a set scored under amendment 4: no early fold passes the share rule but one passes the count rule."""
    from research.fld import inputs as I

    early = [f for f in R.folds() if f["era"] == "early"]
    if any(I.coverage(set_name, f)["covered"] for f in early):
        return False
    return any(count_coverage(set_name, f["fold_id"])["covered"] for f in early)


def run(set_name: str, labels: list, era: str, only_covered: bool = True, mask_set: str | None = None) -> int:
    """one input set x the given labels on one era's screen folds. Resumable per (set, label, era). With `mask_set`,
    training and test rows are restricted to the bars where `mask_set` has any base value and the folds to those it
    covers (the paired comparison vs price-only inputs, FR-019); results go to <set>@<mask_set>."""
    from research.fld import inputs as I
    from research.model_check.core.stats import Days, decile_table

    pre = R.prereg()
    folds = [f for f in R.folds() if f["era"] == era]
    todo = [lab for lab in labels if not out_path(era, set_name, lab.name, mask_set).exists()]
    if not todo:
        return 0
    F = DZ.future()
    cov = {f["fold_id"]: I.coverage(mask_set or set_name, f) for f in folds}
    by_count = mask_set is None and count_rule_set(set_name)
    if by_count:                                     # amendment 4: count-based coverage for a late-starting set
        cov = {k: {**c, **count_coverage(set_name, k)} for k, c in cov.items()}
    folds = [f for f in folds if cov[f["fold_id"]]["covered"] or not only_covered]
    if not folds:
        for lab in todo:
            R.write_json(out_path(era, set_name, lab.name, mask_set), {"status": "not_covered", "coverage": cov})
        return 0
    wt = width_trades() if any(lab.type == "volatility" for lab in todo) else None
    has = None
    if mask_set is not None or by_count:             # amendment 4: a count-covered set trains / tests on its own bars
        has = {p: I.base(mask_set or set_name, p).drop(columns="date").notna().any(axis=1).to_numpy() for p in R.pairs()}
    designs = {}
    for f in folds:
        dz = DZ.design(set_name, f, F, PURGE, STRIDE)
        if has is not None:
            dz.train = {p: dz.train[p] & has[p] for p in dz.pairs}
            dz.test = {p: dz.test[p] & has[p] for p in dz.pairs}
        pi_tr, ti_tr = dz.rows("train")
        pi_te, ti_te = dz.rows("test")
        designs[f["fold_id"]] = (dz, pi_tr, ti_tr, dz.matrix(pi_tr, ti_tr), pi_te, ti_te, dz.matrix(pi_te, ti_te))
    L = _learners()
    for lab in todo:
        t0 = time.time()
        scores = {k: [] for k in L}
        ys, trs, dates, fids, pairs_ = [], [], [], [], []
        wsc = {k: np.full(len(wt), np.nan) for k in L} if wt is not None else {}
        shares = {}
        for f in folds:
            dz, pi_tr, ti_tr, Xtr, pi_te, ti_te, Xte = designs[f["fold_id"]]
            yall = {p: lab.for_fold(f["fold_id"], F[p]) for p in dz.pairs}
            ytr = np.concatenate([yall[p][ti_tr[pi_tr == i]] for i, p in enumerate(dz.pairs)])
            yte = np.concatenate([yall[p][ti_te[pi_te == i]] for i, p in enumerate(dz.pairs)])
            # amendment 3: direction labels learn BUY vs SELL (hold dropped); volatility labels class 2 vs rest
            k_tr = (ytr == 0) | (ytr == 2) if lab.type == "direction" else ytr >= 0
            yb = (ytr[k_tr] == 2).astype(int)
            shares[f["fold_id"]] = float(yb.mean()) if len(yb) else float("nan")
            h = lab.h
            tr_te = np.concatenate([F[p][f"tr_{h}"].to_numpy(float)[ti_te[pi_te == i]] for i, p in enumerate(dz.pairs)])
            dte = np.concatenate([pd.DatetimeIndex(F[p]["date"])[ti_te[pi_te == i]] for i, p in enumerate(dz.pairs)])
            for name, cls in L.items():
                if len(np.unique(yb)) < 2:
                    s = np.full(len(yte), np.nan)
                else:
                    s = cls().fit(Xtr[k_tr], yb).score(Xte)
                scores[name].append(s)
                if lab.type == "volatility":
                    key = pd.Series(np.arange(len(dte)), index=pd.MultiIndex.from_arrays(
                        [np.array(dz.pairs)[pi_te], dte]))
                    m = (wt["fold_id"] == f["fold_id"]).to_numpy()
                    pos = key.reindex(pd.MultiIndex.from_arrays([wt["pair"][m], wt["signal"][m]])).to_numpy()
                    good = np.isfinite(pos)
                    v = np.full(m.sum(), np.nan)
                    v[good] = s[pos[good].astype(int)]
                    wsc[name][np.flatnonzero(m)] = v
            ys.append(yte); trs.append(tr_te); dates.append(dte); fids.append(np.full(len(yte), f["fold_id"]))
        y = np.concatenate(ys).astype(float)
        scored = ((y == 0) | (y == 2)) if lab.type == "direction" else (y >= 0)
        y = np.where(scored, (y == 2).astype(float), np.nan)
        tr_all = np.concatenate(trs)
        d = pd.Series(np.concatenate(dates))
        days = Days.of(d)
        fold_arr = np.concatenate(fids)
        res = {"status": "ok", "label": lab.name, "set": set_name, "era": era, "type": lab.type, "h": lab.h,
               "folds": [f["fold_id"] for f in folds], "coverage": cov, "train_share_class2": shares,
               "coverage_rule": "count" if by_count else "share",
               "features": len(designs[folds[0]["fold_id"]][0].names), "info": designs[folds[0]["fold_id"]][0].info,
               "learners": {}}
        for name in L:
            s = np.concatenate(scores[name])
            own, draws = auc_with_draws(days, s, y)
            ret, _ = auc_with_draws(days, s, np.where(np.isfinite(tr_all), (tr_all > 0).astype(float), np.nan))
            r = {"own_auc": own, "return_auc": ret}
            if lab.type == "direction":
                r["top_decile_net_bp"] = decile_table(days, s, 1e4 * tr_all, fold_arr, pre["cost_bp"])["top_decile_net_bp"]
            else:
                r["width_filter_bp"] = filter_value(wt, wsc[name])
            res["learners"][name] = r
            p = out_path(era, set_name, lab.name, mask_set)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p.with_name(f"{lab.name}__{name}__draws.npy"), draws.astype(np.float32))
        res["seconds"] = round(time.time() - t0, 1)
        R.write_json(out_path(era, set_name, lab.name, mask_set), res)
        lr = res["learners"]
        print(f"   skill {era} {set_name} {lab.name}: own lin {lr['linear']['own_auc']['value']} tree "
              f"{lr['tree']['own_auc']['value']} | ret tree {lr['tree']['return_auc']['value']} ({res['seconds']} s)",
              flush=True)
    return 0
