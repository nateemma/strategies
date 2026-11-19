"""058 labels: function labels, the cached label build, and the look-ahead self-test (FR-007).

Class convention (production): SELL 0, HOLD 1, BUY 2, UNKNOWN -1 (not trained, not scored).
Strategy labels are the provider class's own `get_training_labels` on a frame built by its own steps (inputs.Provider),
conflict resolution and peak filter included, exactly as production trains on them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SELL, HOLD, BUY, UNKNOWN = 0, 1, 2, -1


def ret_sign(df: pd.DataFrame, h: int = 48) -> np.ndarray:
    """BUY if log(close[t+h] / open[t+1]) > 0, SELL if < 0; UNKNOWN when incomplete or exactly 0 (mt2drs's signal)."""
    o = df["open"].to_numpy(float)
    c = df["close"].to_numpy(float)
    n = len(df)
    r = np.full(n, np.nan)
    if n > h:
        r[: n - h] = np.log(c[h:] / o[1: n - h + 1])
    y = np.full(n, UNKNOWN, dtype=int)
    y[r > 0] = BUY
    y[r < 0] = SELL
    return y


def compute(entry, raw: pd.DataFrame, pair: str, provider=None) -> tuple[np.ndarray, np.ndarray]:
    """(labels int array, row-filter pass bool array) on a raw OHLCV frame (full history of one pair)."""
    if entry.fn is not None:
        y = np.asarray(entry.fn(raw, **entry.params), dtype=int)
        frame = raw
    else:
        frame = provider.frame(raw, pair)
        y = provider.labels(frame.drop(columns=[c for c in entry.drop_columns if c in frame.columns]))
        if len(frame) != len(raw):
            raise RuntimeError(f"{entry.name}: provider frame changed the row count ({len(raw)} -> {len(frame)})")
    rf = np.ones(len(frame), bool)
    for col, op, val in entry.row_filter:
        v = frame[col].to_numpy(float)
        rf &= {"gt": v > val, "ge": v >= val, "lt": v < val, "le": v <= val}[op] & np.isfinite(v)
    return y, rf


def selftest(entry, raw: pd.DataFrame, pair: str, provider=None, n: int = 3000, ks=(1500, 2000), bump=0.05) -> dict:
    """Perturb the raw candles at bar k (prices x (1 + bump), volume x 2) and record which label bars change.
    A label at t may depend on bars <= t + H only, so every changed bar must be >= k - H. Measured reach = k - (first
    changed bar). PASS iff reach <= declared horizon at every k (bars after k changing is the label's causal use of
    the past, allowed when entry.uses_past)."""
    base = raw.iloc[-n:].reset_index(drop=True) if len(raw) > n else raw.reset_index(drop=True)
    y0, _ = compute(entry, base, pair, provider)
    reach, after = 0, False
    for k in ks:
        p = base.copy()
        for c in ("open", "high", "low", "close"):
            p.loc[k, c] = p.loc[k, c] * (1 + bump)
        p.loc[k, "volume"] = p.loc[k, "volume"] * 2 + 1
        y1, _ = compute(entry, p, pair, provider)
        ch = np.flatnonzero(y0 != y1)
        if len(ch):
            reach = max(reach, int(k - ch.min()))
            after |= bool((ch > k).any())
    ok = reach <= entry.horizon and (entry.uses_past or not after)
    return {"label": entry.name, "declared_horizon": entry.horizon, "measured_reach": reach,
            "changes_after_k": after, "pass": bool(ok)}
