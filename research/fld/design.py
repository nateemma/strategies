"""059 fold design shared by the proposal and the skill screen: purged training rows, test rows, and the fold's
input features for one input set (research R5, pre-registration "training_rows")."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from research.fld import future as FU
from research.fld import inputs as I
from research.fld import runner as R


@dataclass
class Design:
    fold: dict
    pairs: list[str]
    X: dict[str, np.ndarray]          # per pair, all bars, float32 features
    names: list[str]
    info: dict
    train: dict[str, np.ndarray]      # per pair bool: training rows (purge by `purge`, stride applied)
    test: dict[str, np.ndarray]       # per pair bool: test rows

    def rows(self, role: str, extra: dict[str, np.ndarray] | None = None):
        """(pair index array, bar index array) for a role, optionally ANDed with a per-pair mask."""
        m = self.train if role == "train" else self.test
        pi, ti = [], []
        for i, p in enumerate(self.pairs):
            mm = m[p] if extra is None else (m[p] & extra[p])
            idx = np.flatnonzero(mm)
            pi.append(np.full(len(idx), i)); ti.append(idx)
        return np.concatenate(pi), np.concatenate(ti)

    def matrix(self, pi: np.ndarray, ti: np.ndarray) -> np.ndarray:
        out = np.empty((len(ti), len(self.names)), np.float32)
        for i, p in enumerate(self.pairs):
            m = pi == i
            out[m] = self.X[p][ti[m]]
        return out


def masks(fold: dict, F: dict[str, pd.DataFrame], purge: int, stride: int) -> tuple[dict, dict]:
    train, test = {}, {}
    for p, t in F.items():
        d = pd.DatetimeIndex(t["date"])
        live = R.ohlcv(p)["volume"].to_numpy(float) > 0
        n = len(d)
        idx = np.arange(n)
        first_test = int(np.searchsorted(d, fold["test_start"]))
        train[p] = live & (d >= fold["train_start"]) & (idx + purge < first_test) & (idx % stride == 0)
        test[p] = live & (d >= fold["test_start"]) & (d < fold["test_end"])
    return train, test


def design(set_name: str, fold: dict, F: dict[str, pd.DataFrame], purge: int, stride: int) -> Design:
    tr, te = masks(fold, F, purge, stride)
    full_tr, _ = masks(fold, F, purge, 1)                  # wide-set fits see every training bar's row set
    X, names, info = I.fold_features(set_name, fold, full_tr)
    return Design(fold, list(F), X, names, info, tr, te)


def future(pairs=None) -> dict[str, pd.DataFrame]:
    return FU.build(pairs)
