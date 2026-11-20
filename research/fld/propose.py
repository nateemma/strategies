"""059 label proposal (FR-008-011, research R3): regularised CCA between an input set's features and the future-path
block, fitted per fold on training rows, scored out of sample; raw and with forward volatility partialled out;
positive / null controls; proposed labels (tercile split of a kept combination)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.fld import design as DZ
from research.fld import future as FU
from research.fld import runner as R

PURGE, STRIDE = 96, 8


def _std(A: np.ndarray, mu=None, sd=None):
    if mu is None:
        mu, sd = np.nanmean(A, axis=0), np.nanstd(A, axis=0)
        sd = np.where(sd > 0, sd, 1.0)
    return np.clip(np.nan_to_num((A - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0), -10, 10), mu, sd


def _isqrt(C: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    return V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-9))) @ V.T


def cca(X: np.ndarray, Y: np.ndarray, lam: float, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ridge CCA on standardised blocks: (a: px x k, b: py x k, training canonical correlations)."""
    n = len(X)
    Cxx = X.T @ X / n + lam * np.eye(X.shape[1])
    Cyy = Y.T @ Y / n + lam * np.eye(Y.shape[1])
    Cxy = X.T @ Y / n
    Kx, Ky = _isqrt(Cxx), _isqrt(Cyy)
    U, S, Vt = np.linalg.svd(Kx @ Cxy @ Ky, full_matrices=False)
    k = min(k, len(S))
    return Kx @ U[:, :k], Ky @ Vt.T[:, :k], S[:k]


def _struct(v: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """structure correlations corr(v, y_j)."""
    vz = (v - v.mean()) / (v.std() or 1.0)
    Yz = (Y - Y.mean(axis=0)) / np.where(Y.std(axis=0) > 0, Y.std(axis=0), 1.0)
    return vz @ Yz / len(v)


def y_block(F: pd.DataFrame, partial: bool):
    """(Y, y columns, volatility regressor names, V): the future block (raw; V None) or (partial) its non-volatility
    columns with the volatility regressors V."""
    cols = [c for c, m in FU.columns().items() if m.get("y")]
    if not partial:
        return F[cols].to_numpy(float), cols, [], None
    vcols = FU.VOL_BLOCK
    ycols = [c for c in cols if c not in vcols]
    V = np.column_stack([F[vcols].to_numpy(float)] + [np.abs(F[f"ret_{h}"].to_numpy(float)) for h in FU.H_PATH])
    return F[ycols].to_numpy(float), ycols, vcols + [f"|ret_{h}|" for h in FU.H_PATH], V


def _residualise(Ytr, Vtr, Y, V):
    A = np.column_stack([np.ones(len(Vtr)), Vtr])
    beta, *_ = np.linalg.lstsq(A, Ytr, rcond=None)
    return Y - np.column_stack([np.ones(len(V)), V]) @ beta, beta


def run_fold(dz: DZ.Design, F: dict[str, pd.DataFrame], partial: bool, lam: float, k: int,
             planted: dict | None = None, null_shift: dict | None = None) -> dict:
    pi_tr, ti_tr = dz.rows("train")
    pi_te, ti_te = dz.rows("test")

    def gather(pi, ti):
        Ys, Vs, ret48 = [], [], []
        for i, p in enumerate(dz.pairs):
            m = pi == i
            t = F[p]
            if null_shift is not None:                  # null control: Y rows of random pooled (pair, bar) rows
                t = null_shift[p]
            yb = y_block(t, partial)
            Ys.append(yb[0][ti[m]])
            if partial:
                Vs.append(yb[3][ti[m]])
            ret48.append(t["ret_48"].to_numpy(float)[ti[m]])
        return (np.vstack(Ys), np.vstack(Vs) if partial else None, np.concatenate(ret48), yb[1])

    Xtr, Xte = dz.matrix(pi_tr, ti_tr).astype(float), dz.matrix(pi_te, ti_te).astype(float)
    if planted is not None:
        Xtr = np.column_stack([Xtr, planted["train"]]); Xte = np.column_stack([Xte, planted["test"]])
    Ytr, Vtr, _, ycols = gather(pi_tr, ti_tr)
    Yte, Vte, r48, _ = gather(pi_te, ti_te)
    oktr = np.isfinite(Ytr).all(axis=1) & (np.isfinite(Vtr).all(axis=1) if partial else True)
    okte = np.isfinite(Yte).all(axis=1) & (np.isfinite(Vte).all(axis=1) if partial else True)
    Xtr, Ytr, Xte, Yte, r48 = Xtr[oktr], Ytr[oktr], Xte[okte], Yte[okte], r48[okte]
    beta = None
    if partial:
        Ytr, beta = _residualise(Ytr, Vtr[oktr], Ytr, Vtr[oktr])
        Yte = Yte - np.column_stack([np.ones(okte.sum()), Vte[okte]]) @ beta
    Xs, mx, sx = _std(Xtr)
    Ys, my, sy = _std(Ytr)
    a, b, rho = cca(Xs, Ys, lam, k)
    Xt, _, _ = _std(Xte, mx, sx)
    Yt, _, _ = _std(Yte, my, sy)
    u, v = Xt @ a, Yt @ b
    tr_v = Ys @ b
    terc = np.percentile(tr_v, [100 / 3, 200 / 3], axis=0).T          # (k, 2) training-span tercile cuts
    dates = np.concatenate([pd.DatetimeIndex(F[p]["date"])[ti_te[pi_te == i]] for i, p in enumerate(dz.pairs)])[okte]
    return {"u": u, "v": v, "ret48": r48, "dates": dates, "train_struct": np.array([_struct(Ys @ b[:, j], Ys) for j in range(b.shape[1])]),
            "test_struct": np.array([_struct(v[:, j], Yt) for j in range(v.shape[1])]), "ycols": ycols,
            "train_rho": rho, "weights": {"b": b, "my": my, "sy": sy, "beta": beta, "terciles": terc}, "n_train": int(len(Xtr)),
            "n_test": int(len(Xte))}


def align(ref: np.ndarray, S: np.ndarray) -> tuple[list[int], list[float]]:
    """greedy match of S's rows (pairs) to ref's rows by |corr| of structure-correlation vectors; returns, for each
    reference pair, the matched index and the sign to apply."""
    k = len(ref)
    C = np.array([[np.corrcoef(ref[i], S[j])[0, 1] for j in range(len(S))] for i in range(k)])
    order, signs, used = [], [], set()
    for i in np.argsort(-np.abs(C).max(axis=1)):
        j = max((j for j in range(len(S)) if j not in used), key=lambda j: abs(C[i, j]))
        used.add(j)
        order.append((i, j, np.sign(C[i, j]) or 1.0))
    order.sort()
    return [j for _, j, _ in order], [s for _, _, s in order]


def summarise_run(parts: dict[str, dict], eras: dict[str, str]) -> dict:
    """align pairs to the first fold, pool test scores per era, CIs."""
    from research.model_check.core.stats import Days, score_ci

    fids = list(parts)
    ref = parts[fids[0]]["train_struct"]
    k = ref.shape[0]
    pooled = {e: {"u": [[] for _ in range(k)], "v": [[] for _ in range(k)], "r": [], "d": []} for e in ("early", "late")}
    stab = [[] for _ in range(k)]
    loads = [{e: [] for e in ("early", "late")} for _ in range(k)]
    for fid in fids:
        p = parts[fid]
        idx, sg = align(ref, p["train_struct"])
        e = eras[fid]
        for j in range(k):
            pooled[e]["u"][j].append(sg[j] * p["u"][:, idx[j]])
            pooled[e]["v"][j].append(sg[j] * p["v"][:, idx[j]])
            stab[j].append(abs(np.corrcoef(ref[j], p["train_struct"][idx[j]])[0, 1]))
            loads[j][e].append(sg[j] * p["test_struct"][idx[j]])
        pooled[e]["r"].append(p["ret48"]); pooled[e]["d"].append(p["dates"])
    ycols = parts[fids[0]]["ycols"]
    alignment = {fid: align(ref, parts[fid]["train_struct"]) for fid in fids}
    out = []
    for j in range(k):
        row = {"pair": j + 1, "stability": round(float(np.mean(stab[j])), 4), "eras": {}}
        for e in ("early", "late"):
            if not pooled[e]["d"]:
                continue
            d = pd.Series(np.concatenate(pooled[e]["d"]))
            days = Days.of(d)
            u, v, r = (np.concatenate(pooled[e][x][j]) if x != "r" else np.concatenate(pooled[e]["r"]) for x in ("u", "v", "r"))
            L = np.mean(loads[j][e], axis=0)
            top = np.argsort(-np.abs(L))[:5]
            row["eras"][e] = {"strength": score_ci(days, u, v, "rank_ic"), "ret_corr": score_ci(days, u, r, "rank_ic"),
                              "loadings_top5": {ycols[t]: round(float(L[t]), 3) for t in top},
                              "vol_mass": round(float(np.sum(np.abs(L[[i for i, c in enumerate(ycols) if c in FU.VOL_BLOCK]]))
                                                    / max(np.sum(np.abs(L)), 1e-9)), 3)}
        row["above_chance_both"] = all(row["eras"].get(e, {}).get("strength", {}).get("ci", [0])[0] > 0
                                       for e in ("early", "late"))
        out.append(row)
    return {"pairs": out, "ycols": ycols, "alignment": {f: {"index": [int(i) for i in a[0]], "sign": [float(x) for x in a[1]]}
                                                     for f, a in alignment.items()}}


def propose(set_name: str, partial: bool, planted_col: str | None = None, null: bool = False) -> dict:
    pre = R.prereg()
    c = pre["cca"]
    F = DZ.future()
    parts, weights, info = {}, {}, {}
    rng = np.random.default_rng(7)
    null_tables = None
    if null:                                           # pre-registration controls.cca_null
        ycols = [c for c, m in FU.columns().items() if m.get("y")]
        pool = np.vstack([F[p][ycols].to_numpy(float) for p in F])
        g = np.random.default_rng(7)
        null_tables = {}
        for p in F:
            t = F[p].copy()
            t[ycols] = pool[g.integers(0, len(pool), size=len(t))]
            null_tables[p] = t
    for fold in R.folds():
        dz = DZ.design(set_name, fold, F, PURGE, STRIDE)
        planted = None
        if planted_col is not None:
            def col(role):
                pi, ti = dz.rows(role)
                z = np.concatenate([F[p][planted_col].to_numpy(float)[ti[pi == i]] for i, p in enumerate(dz.pairs)])
                z = np.nan_to_num((z - np.nanmean(z)) / (np.nanstd(z) or 1.0))
                return 0.2 * z + rng.normal(size=len(z))
            planted = {"train": col("train"), "test": col("test")}
        shift = null_tables if null else None
        r = run_fold(dz, F, partial, c["lambda"], c["k"], planted, shift)
        parts[fold["fold_id"]] = r
        weights[fold["fold_id"]] = r["weights"]
        info[fold["fold_id"]] = {"n_train": r["n_train"], "n_test": r["n_test"],
                                 "train_rho": np.round(r["train_rho"], 4).tolist(), **dz.info}
        print(f"   propose {set_name} {'partial' if partial else 'raw'} {fold['fold_id']}: train {r['n_train']} "
              f"test {r['n_test']} rho {np.round(r['train_rho'], 3).tolist()}", flush=True)
    s = summarise_run(parts, {f["fold_id"]: f["era"] for f in R.folds()})
    s["folds"] = info
    return s, weights


class Proposed:
    """a CCA-proposed label (research R3): per fold, the aligned pair's future-side weights and training terciles."""

    def __init__(self, name: str, partial: bool, pair: int, weights: dict, alignment: dict):
        self.name, self.partial, self.pair = name, partial, pair
        self.kind, self.h, self.state, self.source, self.type = "cca", 48, "all", "proposed", "direction"
        self._w = {}
        for fid, w in weights.items():
            j, sg = alignment[fid]["index"][pair - 1], alignment[fid]["sign"][pair - 1]
            lo, hi = w["terciles"][j]
            self._w[fid] = (w, j, sg, (lo, hi) if sg > 0 else (-hi, -lo))

    def for_fold(self, fold_id: str, F: pd.DataFrame) -> np.ndarray:
        from research.fld.labels import _three

        w, j, sg, (lo, hi) = self._w[fold_id]
        Y, _, _, V = y_block(F, self.partial)
        if self.partial:
            Y = Y - np.column_stack([np.ones(len(V)), V]) @ w["beta"]
        known = np.isfinite(Y).all(axis=1) & (np.isfinite(V).all(axis=1) if self.partial else True)
        Ys, _, _ = _std(Y, w["my"], w["sy"])
        v = sg * (Ys @ w["b"][:, j])
        return _three(v >= hi, v <= lo, known)
