"""059 future-path statistics (FR-001-003, research R2): per pair and bar t, statistics of bars t+1 .. t+h only,
with close[t] as the reference; sigma96 (trailing 96-bar std of 1-bar log returns) is the one declared past
quantity, used to scale thresholds. A window that contains a filled (gap) bar, or starts on one, is unknown (NaN).

Also: the present-state columns the label grid conditions on (bb_width, dymi_period; causal), and the leak check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from research.fld import runner as R

H_RET = (1, 2, 4, 8, 16, 32, 48, 96)
H_PATH = (8, 16, 48, 96)
H_BF, K_BF = (16, 48), (1, 2)
H_XS = (8, 16, 48)
SIGMA_N = 96
MIN_XS_PAIRS = 6


def columns() -> dict[str, dict]:
    """every statistic: kind, horizon, whether it uses sigma96, whether it is in the CCA future block."""
    c = {}
    for h in H_RET:
        c[f"ret_{h}"] = {"kind": "ret", "h": h, "sigma": False, "y": True}
    for h in H_PATH:
        for k in ("mfe", "mae", "rv", "rng"):
            c[f"{k}_{h}"] = {"kind": k, "h": h, "sigma": False, "y": True}
        c[f"tr_{h}"] = {"kind": "tr", "h": h, "sigma": False, "y": False}        # trade return open[t+1]->close[t+h]
    for h in H_BF:
        for k in K_BF:
            c[f"bfirst_{h}_k{k}"] = {"kind": "bfirst", "h": h, "k": k, "sigma": True, "y": True}
    for h in H_XS:
        c[f"xs_rank_{h}"] = {"kind": "xs_rank", "h": h, "sigma": False, "y": True}
        c[f"mkt_rel_{h}"] = {"kind": "mkt_rel", "h": h, "sigma": True, "y": True}
    return c


VOL_BLOCK = [f"{k}_{h}" for h in H_PATH for k in ("rv", "rng")]       # + |ret_h| (built where used)


def _fwd(a: np.ndarray, h: int) -> np.ndarray:
    """(n, h) view of a[t+1 .. t+h]; rows past n-h-1 are NaN."""
    n = len(a)
    out = np.full((n, h), np.nan)
    if n > h:
        out[: n - h] = sliding_window_view(a[1:], h)[: n - h]
    return out


def sigma96(close: np.ndarray) -> np.ndarray:
    r = np.diff(np.log(close), prepend=np.nan)
    return pd.Series(r).rolling(SIGMA_N).std().to_numpy()


def per_pair(df: pd.DataFrame) -> pd.DataFrame:
    """per-pair statistics (all but the cross-sectional ones) + sigma96 and the gap mask."""
    o, hi, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    gap = R.gap_bar(df).astype(float)
    lc = np.log(c)
    r = np.diff(lc, prepend=np.nan)
    sig = sigma96(c)
    out = {"date": df["date"].to_numpy(), "sigma96": sig}
    bad = {}
    for h in sorted(set(H_RET) | set(H_PATH) | set(H_BF) | set(H_XS)):
        g = np.nan_to_num(_fwd(gap, h), nan=1.0).max(axis=1) > 0
        bad[h] = g | (gap > 0)
    for h in H_RET:
        v = np.full(len(c), np.nan)
        v[: len(c) - h] = lc[h:] - lc[: len(c) - h]
        out[f"ret_{h}"] = np.where(bad[h], np.nan, v)
    for h in H_PATH:
        wc, wh, wl, wr = _fwd(c, h), _fwd(hi, h), _fwd(lo, h), _fwd(r, h)
        with np.errstate(invalid="ignore", divide="ignore"):
            mfe = np.log(np.max(wc, axis=1) / c)
            mae = -np.log(np.min(wc, axis=1) / c)
            rv = np.std(wr, axis=1)
            rng = np.log(np.max(wh, axis=1) / np.min(wl, axis=1))
            tr = np.full(len(c), np.nan)
            tr[: len(c) - h] = lc[h:] - np.log(o[1: len(c) - h + 1])
        for k, v in (("mfe", mfe), ("mae", mae), ("rv", rv), ("rng", rng), ("tr", tr)):
            out[f"{k}_{h}"] = np.where(bad[h], np.nan, v)
    for h in H_BF:
        wh, wl = _fwd(hi, h), _fwd(lo, h)
        for k in K_BF:
            up = c * np.exp(k * sig * np.sqrt(h))
            dn = c * np.exp(-k * sig * np.sqrt(h))
            hu, hd = wh >= up[:, None], wl <= dn[:, None]
            iu = np.where(hu.any(axis=1), hu.argmax(axis=1), h)
            idn = np.where(hd.any(axis=1), hd.argmax(axis=1), h)
            v = np.where(iu < idn, 1.0, np.where(idn < iu, -1.0, 0.0))
            out[f"bfirst_{h}_k{k}"] = np.where(bad[h] | ~np.isfinite(sig) | np.isnan(wh[:, -1]), np.nan, v)
    return pd.DataFrame(out)


def cross_sectional(tabs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """adds xs_rank_h and mkt_rel_h to each pair's table (bars with >= MIN_XS_PAIRS pairs known)."""
    for h in H_XS:
        wide = pd.concat({p: t.set_index("date")[f"ret_{h}"] for p, t in tabs.items()}, axis=1)
        cnt = wide.notna().sum(axis=1)
        rank = wide.rank(axis=1, pct=True).where(cnt >= MIN_XS_PAIRS)
        med = wide.median(axis=1).where(cnt >= MIN_XS_PAIRS)
        for p, t in tabs.items():
            idx = pd.DatetimeIndex(t["date"])
            t[f"xs_rank_{h}"] = rank[p].reindex(idx).to_numpy()
            dev = (t[f"ret_{h}"].to_numpy() - med.reindex(idx).to_numpy())
            with np.errstate(invalid="ignore", divide="ignore"):
                t[f"mkt_rel_{h}"] = dev / (t["sigma96"].to_numpy() * np.sqrt(h))
    return tabs


def states(df: pd.DataFrame) -> pd.DataFrame:
    """present-state columns (causal): bb_width (20, 2) and its trailing 30-day bottom-tercile flag; dymi_period
    (DataframePopulator.calc_dymi_fast's period rule) and the burst flag (< 14)."""
    c = df["close"].astype(float)
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std(ddof=0)
    bbw = (4 * sd / mid).to_numpy()
    q = pd.Series(bbw).rolling(30 * 96, min_periods=10 * 96).quantile(1 / 3).to_numpy()
    sd5 = c.rolling(5).std()
    v = (sd5 / sd5.rolling(10).mean().replace(0, 1.0)).round().replace(0, 1.0)
    period = (14.0 / v).fillna(14.0).clip(5, 30).astype(int).to_numpy()
    return pd.DataFrame({"date": df["date"].to_numpy(), "bb_width": bbw,
                         "low_bbw": np.where(np.isfinite(q), bbw <= q, False), "dymi_period": period,
                         "burst": period < 14})


def build(pairs: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """all statistics + states for every pair, cached by code hash."""
    pairs = list(pairs or R.pairs())
    d = R.CACHE / "future" / R.code_hash("future", pairs, files=("future.py", "runner.py"))
    if d.exists() and all((d / f"{p.replace('/', '_')}.parquet").exists() for p in pairs):
        return {p: pd.read_parquet(d / f"{p.replace('/', '_')}.parquet") for p in pairs}
    tabs = {}
    for p in pairs:
        df = R.ohlcv(p)
        t = per_pair(df)
        s = states(df)
        tabs[p] = pd.concat([t, s.drop(columns="date")], axis=1)
    tabs = cross_sectional(tabs)
    d.mkdir(parents=True, exist_ok=True)
    for p, t in tabs.items():
        t.to_parquet(d / f"{p.replace('/', '_')}.parquet", index=False)
    return tabs


def leak_check(frames: dict[str, pd.DataFrame], pair: str, ks=(2000, 3000, 4000), bump: float = 1.05) -> dict:
    """perturb bar k of `pair`; statistic s at bar t may change only for t in [k - h, k] (its own future window and
    its reference bar), plus [k, k + SIGMA_N] for sigma-scaled ones. Anything else is a leak (FR-002)."""
    def comp(fr):
        t = {p: per_pair(f) for p, f in fr.items()}
        return cross_sectional(t)

    base = comp(frames)[pair]
    res = {}
    for k in ks:
        pf = dict(frames)
        f = frames[pair].copy()
        for col in ("open", "high", "low", "close"):
            f.loc[k, col] *= bump
        f.loc[k, "volume"] = f.loc[k, "volume"] * 2 + 1
        pf[pair] = f
        pert = comp(pf)[pair]
        for name, meta in columns().items():
            a, b = base[name].to_numpy(float), pert[name].to_numpy(float)
            ch = np.flatnonzero(~np.isclose(a, b, equal_nan=True))
            lo_ok = k - meta["h"]
            hi_ok = k + (SIGMA_N if meta["sigma"] else 0)         # sigma96[k+96] uses r[k+1] = log(c[k+1]/c[k])
            bad = ch[(ch < lo_ok) | (ch > hi_ok)]
            r = res.setdefault(name, {"pass": True, "changed": 0, "outside": []})
            r["changed"] += int(len(ch))
            if len(bad):
                r["pass"] = False
                r["outside"] += [int(x) for x in bad[:5]]
    return res
