"""058 fold data: per-fold scaling (training rows only, Constitution XI), purged row roles, lazy windows.

Rows are (pair, bar index t) on each pair's continuous full-history frame; a window is the W bars ending at t, drawn
from real preceding bars (no zero padding: rows without W bars of history are excluded).

Roles for a fold with test window [test_start, test_end) and label horizon H (bars):
  test   test_start <= date[t] < test_end
  val    val_start <= date[t] and t + H < first test bar        (the last `val_fraction` of the training span)
  train  train_start <= date[t] and t + H < first val bar        (purged by H from validation)
A row needs a known label (y != -1) and, if the label declares a row filter, a passing last bar (train and val only;
test rows are all scored, as the card scores every bar).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import RobustScaler

CLIP = 10.0


@dataclass
class PairData:
    pair: str
    date: np.ndarray            # datetime64[ns, UTC] as int64 ns
    X: np.ndarray               # (n, F) unscaled float32
    y: np.ndarray               # (n,) int
    rf: np.ndarray              # (n,) bool


def _ts(s) -> int:
    return pd.Timestamp(s, tz="UTC").value


def to_ns(dates) -> np.ndarray:
    """int64 nanoseconds since epoch, whatever the datetime unit pandas chose"""
    return pd.to_datetime(pd.Series(dates), utc=True).to_numpy("datetime64[ns]").astype("int64")


def load_pairs(inputs: str, label: str, pairs: list[str]) -> tuple[list[PairData], list[str]]:
    from research.flh.inputs import load_inputs, load_labels

    out, cols = [], None
    for pair in pairs:
        f, cols = load_inputs(inputs, pair)
        lab = load_labels(label, pair)
        m = f[["date"]].merge(lab, on="date", how="left")
        y = m["y"].fillna(-1).astype(int).to_numpy()
        rf = m["rf"].fillna(False).astype(bool).to_numpy()
        X = f[cols].to_numpy(np.float32)
        out.append(PairData(pair, to_ns(f["date"]), X, y, rf))
    return out, cols


@dataclass
class FoldData:
    pairs: list[PairData]
    Xs: list[np.ndarray]                    # per pair scaled (n, F) float32
    rows: dict[str, list[np.ndarray]]       # role -> per pair array of bar indices t
    W: int
    centre: np.ndarray
    scale: np.ndarray
    fit_start: str
    fit_end: str

    def windows(self, role: str):
        """(pair index, t) arrays for a role"""
        pi = np.concatenate([np.full(len(r), i) for i, r in enumerate(self.rows[role])]) if self.rows[role] else []
        t = np.concatenate(self.rows[role]) if self.rows[role] else []
        return np.asarray(pi, int), np.asarray(t, int)

    def batch(self, pi: np.ndarray, t: np.ndarray) -> np.ndarray:
        """(B, W, F) float32 windows ending at t"""
        out = np.empty((len(t), self.W, self.Xs[0].shape[1]), np.float32)
        for i in np.unique(pi):
            m = pi == i
            v = sliding_window_view(self.Xs[i], self.W, axis=0)        # (n-W+1, F, W)
            out[m] = np.transpose(v[t[m] - self.W + 1], (0, 2, 1))
        return out

    def labels(self, role: str) -> np.ndarray:
        pi, t = self.windows(role)
        return np.array([self.pairs[i].y[j] for i, j in zip(pi, t)], int) if len(t) else np.array([], int)

    def counts(self) -> dict:
        out = {}
        for role in self.rows:
            y = self.labels(role)
            out[role] = {"rows": int(len(y)),
                         **{c: int((y == v).sum()) for c, v in (("sell", 0), ("hold", 1), ("buy", 2))}}
        return out


def fold_data(pairs: list[PairData], fold: dict, H: int, W: int, val_fraction: float = 0.2,
              use_row_filter: bool = True, test_only: bool = False, scaler: tuple | None = None) -> FoldData:
    tr0, te0, te1 = _ts(fold["train_start"]), _ts(fold["test_start"]), _ts(fold["test_end"])
    # validation start: the last val_fraction of the training span by time (pooled; the same cut for every pair)
    span = [p.date[(p.date >= tr0) & (p.date < te0)] for p in pairs]
    alld = np.sort(np.concatenate([s for s in span if len(s)]))
    v0 = int(alld[int(len(alld) * (1 - val_fraction))]) if len(alld) else te0
    rows = {"train": [], "val": [], "test": []}
    for p in pairs:
        n = len(p.date)
        idx = np.arange(n)
        ok_w = idx >= W - 1
        known = p.y >= 0
        first_test = int(np.searchsorted(p.date, te0))
        first_val = int(np.searchsorted(p.date, v0))
        filt = p.rf if use_row_filter else np.ones(n, bool)
        test = ok_w & (p.date >= te0) & (p.date < te1)
        val = ok_w & known & filt & (p.date >= v0) & (idx + H < first_test)
        train = ok_w & known & filt & (p.date >= tr0) & (idx + H < first_val)
        rows["test"].append(idx[test])
        rows["val"].append(np.array([], int) if test_only else idx[val])
        rows["train"].append(np.array([], int) if test_only else idx[train])
    if scaler is None:
        fit = np.concatenate([p.X[r] for p, r in zip(pairs, rows["train"]) if len(r)])
        fit = np.nan_to_num(fit, nan=0.0, posinf=0.0, neginf=0.0)
        rs = RobustScaler().fit(fit)
        centre, scale = rs.center_.astype(np.float32), rs.scale_.astype(np.float32)
        fs = min(int(p.date[r[0]]) for p, r in zip(pairs, rows["train"]) if len(r))
        fe = max(int(p.date[r[-1]]) for p, r in zip(pairs, rows["train"]) if len(r))
        fit_start, fit_end = str(pd.Timestamp(fs, tz="UTC")), str(pd.Timestamp(fe, tz="UTC"))
    else:
        centre, scale, fit_start, fit_end = scaler
    Xs = []
    for p in pairs:
        x = np.nan_to_num(p.X, nan=0.0, posinf=0.0, neginf=0.0)
        Xs.append(np.clip((x - centre) / scale, -CLIP, CLIP).astype(np.float32))
    return FoldData(pairs, Xs, rows, W, centre, scale, fit_start, fit_end)
