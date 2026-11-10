"""047 R9: present-state geometry of each crossing series at every panel row (shared by stage 0 and stage 2)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.crossing_voi import grammar as G
from research.crossing_voi.events import crossings, pair_frame

CAP_SINCE = 960


def _since(cross: np.ndarray) -> np.ndarray:
    idx = np.arange(len(cross))
    last = np.maximum.accumulate(np.where(cross, idx, -1))
    return np.where(last >= 0, np.minimum(idx - last, CAP_SINCE), CAP_SINCE).astype(float)


def pair_features(f: pd.DataFrame, sid: str) -> np.ndarray:
    """(n_bars, k) feature matrix: gap, d1, d4, gap/std96, bars since last crossing, extras (R9)."""
    _, fam, a, b, extras = G.BY_ID[sid]
    g = G.series(f, sid)
    gs = pd.Series(g)
    up, dn = crossings(g)
    cols = [g, gs.diff(1).to_numpy(), gs.diff(4).to_numpy(),
            (gs / gs.rolling(96, min_periods=48).std()).to_numpy(), _since(up | dn)]
    close = f["close"].to_numpy(float)
    for x in extras:
        if x == "atr":
            cols.append(g / (f["base:atr_pct"].to_numpy(float) * close))
        elif x == "close":
            cols.append(g / close)
        elif x.startswith(("ema:", "sma:")):
            kind, s, l = x.split(":")
            s, l = int(s), int(l)
            w = (2 / (s + 1) - 2 / (l + 1)) if kind == "ema" else (1 / s - 1 / l)
            cols.append(-g / w / close)
    X = np.stack(cols, axis=1).astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    return X


def row_features(rows, sid: str, frames: dict | None = None) -> np.ndarray:
    out = None
    for pair, d, ok, keep, start in rows.seg:
        f = frames[pair] if frames is not None else pair_frame(pair)
        X = pair_features(f, sid)
        if out is None:
            out = np.full((rows.n, X.shape[1]), np.nan, np.float32)
        out[start:start + len(keep)] = X[keep]
    return out
