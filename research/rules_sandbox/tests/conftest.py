"""Tests read the committed fixture only (FR-028): `fixture_cache` serves it through the cache's own functions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.exit_coupling import paths as P
from research.rules_sandbox import cache as C

FIX = Path(__file__).resolve().parents[1] / "fixtures"
FOLD = "f00"


def _bars(pair: str):
    z = np.load(FIX / "bars.npz")
    k = pair.replace("/", "_")
    return (P.Bars(open=z[f"{k}__open"], high=z[f"{k}__high"], low=z[f"{k}__low"], close=z[f"{k}__close"],
                   atr=z[f"{k}__atr"], rvol=z[f"{k}__rvol"], gm=z[f"{k}__gm"]),
            z[f"{k}__volume"], z[f"{k}__dates"].astype("datetime64[ns]"))


@pytest.fixture
def fixture_cache(monkeypatch):
    def load_table(source, fold, seed, window="test", expected_key=None, path=None):
        if (source, fold, seed, window) != ("ARO", FOLD, 1, "test"):
            raise C.CacheRefused(f"fixture has no {source} {fold} seed {seed} {window}")
        t = pd.read_parquet(FIX / "ARO_f00.parquet")
        t["date"] = pd.to_datetime(t["date"], utc=True)
        return t

    def load_volreg():
        s = pd.read_parquet(FIX / "volreg.parquet")["volreg"]
        s.index = pd.to_datetime(s.index, utc=True)
        return s

    monkeypatch.setattr(C, "load_table", load_table)
    monkeypatch.setattr(C, "load_bars", _bars)
    monkeypatch.setattr(C, "load_ticks", lambda pair: None)
    monkeypatch.setattr(C, "load_volreg", load_volreg)
    monkeypatch.setattr(C, "path_for", lambda *a, **k: FIX / "absent.parquet")
    monkeypatch.setattr(C, "BARS", FIX)
    return C


@pytest.fixture
def book_g24():
    return json.loads((FIX / "wf_aro_g24.json").read_text())


@pytest.fixture
def book_width():
    return json.loads((FIX / "w_aro.json").read_text())


def flat_bars(n=400, price=100.0, volume=1000.0):
    """Quiet bars: nothing exits before the force-exit unless a test moves the price."""
    x = np.full(n, price, dtype=float)
    return P.Bars(open=x.copy(), high=x.copy(), low=x.copy(), close=x.copy(), atr=np.full(n, 0.01), rvol=np.ones(n), gm=np.zeros(n)), \
        np.full(n, volume), np.datetime64("2023-01-01T00:00:00", "ns") + np.arange(n) * np.timedelta64(15, "m")
