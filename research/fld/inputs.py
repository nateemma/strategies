"""059 input sets (FR-004-007, research R4): base tables per pair, causality check, coverage, trailing summaries,
and per-fold assembly (wide sets: de-duplication and PCA fitted per fold on training rows, Constitution XI).

A builder has the signature builder(pair, ohlcv) -> DataFrame(date, <columns>): it must be causal in `ohlcv`
(checked by perturbation and truncation) and in any external table it reads (external tables are lagged by the
builder; their own causality is the source study's recorded check).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from research.fld import runner as R
from research.fld.registry import input_set


# ------------------------------------------------------------------ base tables
def base(name: str, pair: str) -> pd.DataFrame:
    """date + the set's base columns, aligned to the pair's OHLCV dates (left join; absent = NaN)."""
    e = input_set(name)
    px = R.ohlcv(pair)
    if e.provider is not None:
        from research.flh.inputs import build_inputs, inputs_dir, load_inputs

        if inputs_dir(e.provider)[1] is None:
            build_inputs(e.provider)                    # flh's frame cache + its perturbation check
        f, cols = load_inputs(e.provider, pair)
        f = f[["date"] + cols].copy()
    else:
        f = e.builder(pair, px)
    f["date"] = pd.to_datetime(f["date"], utc=True)
    out = px[["date"]].merge(f, on="date", how="left")
    if len(out) != len(px):
        raise RuntimeError(f"{name} {pair}: builder returned duplicate dates")
    return out


def columns_of(name: str) -> list[str]:
    return [c for c in base(name, R.pairs()[0]).columns if c != "date"]


def causal_check(name: str, pair: str | None = None, n: int = 4000, k: int = 3000) -> dict:
    """FR-005. Provider sets: research/flh's perturbation check. Builder sets: perturb bar k of the OHLCV fed to the
    builder (no value before k may change) and truncate the OHLCV at k (values before k must equal the full build)."""
    e = input_set(name)
    pair = pair or R.pairs()[2]
    if e.provider is not None:
        from research.flh.inputs import Provider, causal_check as flh_check
        from research.flh.registry import inputs as flh_inputs

        return flh_check(e.provider, Provider(flh_inputs(e.provider).strategy), pair)
    px = R.ohlcv(pair).iloc[-n:].reset_index(drop=True)

    def vals(p):
        f = e.builder(pair, p)
        f["date"] = pd.to_datetime(f["date"], utc=True)
        return p[["date"]].merge(f, on="date", how="left").drop(columns="date").to_numpy(float)

    a = vals(px)
    p = px.copy()
    for c in ("open", "high", "low", "close"):
        p.loc[k, c] *= 1.05
    p.loc[k, "volume"] = p.loc[k, "volume"] * 2 + 1
    b = vals(p)
    pert_bad = np.flatnonzero((~np.isclose(a[:k], b[:k], equal_nan=True)).any(axis=1))
    t = vals(px.iloc[:k].reset_index(drop=True))
    trunc_bad = np.flatnonzero((~np.isclose(a[:k], t, equal_nan=True)).any(axis=1))
    return {"input_set": name, "pass": len(pert_bad) == 0 and len(trunc_bad) == 0,
            "first_changed_before_k": int(pert_bad[0]) if len(pert_bad) else None,
            "first_truncation_diff": int(trunc_bad[0]) if len(trunc_bad) else None}


# ------------------------------------------------------------------ summaries
def summarise(X: np.ndarray, names: list[str], windows=(16, 64, 256)) -> tuple[np.ndarray, list[str]]:
    """current value + trailing mean and change (x_t - x_{t-w+1}) for each window: 1 + 2 * len(windows) per column."""
    df = pd.DataFrame(X, columns=names)
    parts, out_names = [X], list(names)
    for w in windows:
        parts.append(df.rolling(w, min_periods=w).mean().to_numpy())
        parts.append((df - df.shift(w - 1)).to_numpy())
        out_names += [f"{c}__m{w}" for c in names] + [f"{c}__d{w}" for c in names]
    return np.hstack(parts).astype(np.float32), out_names


def summarised(name: str, pair: str) -> tuple[pd.DataFrame, list[str]]:
    """cached summary table of a narrow set (date + features)."""
    e = input_set(name)
    d = R.CACHE / "inputs" / f"{name}__{R.code_hash('inputs', name, e.summary, files=('inputs.py', 'builtin.py', 'runner.py'))}"
    p = d / f"{pair.replace('/', '_')}.parquet"
    if p.exists():
        f = pd.read_parquet(p)
        return f, [c for c in f.columns if c != "date"]
    b = base(name, pair)
    cols = [c for c in b.columns if c != "date"]
    X, names = summarise(b[cols].to_numpy(float), cols, e.summary["windows"])
    f = pd.DataFrame(X, columns=names)
    f.insert(0, "date", b["date"].to_numpy())
    d.mkdir(parents=True, exist_ok=True)
    f.to_parquet(p, index=False)
    return f, names


# ------------------------------------------------------------------ coverage
def coverage(name: str, fold: dict) -> dict:
    """covered iff >= 80% of the fold's test bars and >= 50% of its training bars (volume > 0) have any base value."""
    tr_n = tr_k = te_n = te_k = 0
    for pair in R.pairs():
        b = base(name, pair)
        px = R.ohlcv(pair)
        live = px["volume"].to_numpy(float) > 0
        has = b.drop(columns="date").notna().any(axis=1).to_numpy()
        d = b["date"]
        tr = live & (d >= fold["train_start"]).to_numpy() & (d < fold["test_start"]).to_numpy()
        te = live & (d >= fold["test_start"]).to_numpy() & (d < fold["test_end"]).to_numpy()
        tr_n += tr.sum(); tr_k += (tr & has).sum(); te_n += te.sum(); te_k += (te & has).sum()
    tr_s, te_s = tr_k / max(tr_n, 1), te_k / max(te_n, 1)
    return {"train_share": round(float(tr_s), 4), "test_share": round(float(te_s), 4),
            "covered": bool(te_s >= 0.8 and tr_s >= 0.5)}


# ------------------------------------------------------------------ per-fold assembly
def fold_features(name: str, fold: dict, train_mask: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], list[str], dict]:
    """per pair float32 feature matrix (all bars) for one fold. Narrow sets: the cached summaries. Wide sets: drop
    columns with |rho| > 0.95 to an earlier kept column on this fold's training rows, PCA(k) fitted on those rows
    (median / IQR standardised), then summaries of the components. `train_mask[pair]` marks the training rows."""
    e = input_set(name)
    first = base(name, R.pairs()[0])
    ncols = first.shape[1] - 1
    if ncols <= e.wide:
        out = {}
        for pair in R.pairs():
            f, names = summarised(name, pair)
            out[pair] = f[names].to_numpy(np.float32)
        return out, names, {"kind": "narrow", "base_columns": ncols}
    cols = [c for c in first.columns if c != "date"]
    del first
    # pass 1 (one pair at a time; ind045 is ~1 GB per pair): the fold's training rows, every 8th
    fit = np.vstack([base(name, p)[cols].to_numpy(np.float32)[train_mask[p]][::8] for p in R.pairs()]).astype(float)
    med = np.nanmedian(fit, axis=0)
    iqr = np.nanpercentile(fit, 75, axis=0) - np.nanpercentile(fit, 25, axis=0)
    iqr = np.where(iqr > 0, iqr, 1.0)
    Z = np.nan_to_num((fit - med) / iqr, nan=0.0, posinf=0.0, neginf=0.0)
    del fit
    sd = Z.std(axis=0)
    live = np.flatnonzero(sd > 0)
    corr = np.corrcoef(Z[:, live], rowvar=False)
    keep = []
    for a, j in enumerate(live):
        if not any(abs(corr[a, b]) > 0.95 for b, _ in keep):
            keep.append((a, j))
    keep = [j for _, j in keep]
    pca = PCA(n_components=min(e.pca_k, len(keep)), random_state=1).fit(np.clip(Z[:, keep], -10, 10))
    del Z
    out, names = {}, None
    for pair in R.pairs():                              # pass 2: project every bar, then summarise
        x = np.nan_to_num((base(name, pair)[cols].to_numpy(float) - med) / iqr, nan=0.0, posinf=0.0, neginf=0.0)
        pcs = pca.transform(np.clip(x[:, keep], -10, 10))
        del x
        X, names = summarise(pcs, [f"pc{i + 1}" for i in range(pcs.shape[1])], e.summary["windows"])
        out[pair] = X
    return out, names, {"kind": "wide", "base_columns": ncols, "kept_after_dedup": len(keep),
                        "pca_explained": round(float(pca.explained_variance_ratio_.sum()), 4)}

