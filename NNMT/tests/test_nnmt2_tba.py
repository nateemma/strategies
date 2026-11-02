"""041 follow-up: NNMT2_LR_RI_TBA -- the signal head on the ATR triple barrier (037 tbatr)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

STRAT = Path(__file__).resolve().parents[2]
for p in (STRAT, STRAT / "NNMT", STRAT / "NNNC", STRAT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

pytest.importorskip("mlx.core")

from NNMT2_LR_RI import NNMT2_LR_RI  # noqa: E402
from NNMT2_LR_RI_TBA import NNMT2_LR_RI_TBA  # noqa: E402


def _bars(close):
    c = np.asarray(close, float)
    return pd.DataFrame({"open": c, "high": c * 1.001, "low": c * 0.999, "close": c})


def test_signal_classes_follow_the_atr_barrier():
    s = NNMT2_LR_RI_TBA.__new__(NNMT2_LR_RI_TBA)
    rng = np.random.default_rng(0)
    base = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, 200)))      # ATR(14)/close ~0.2-0.3% -> barrier ~1%
    up = np.r_[base[:100], base[99] * np.linspace(1, 1.05, 10), np.full(100, base[99] * 1.05)]
    dn = np.r_[base[:100], base[99] * np.linspace(1, 0.95, 10), np.full(100, base[99] * 0.95)]
    flat = np.r_[base[:100], np.full(110, base[99])]
    assert s.signal_labels(_bars(up))[99] == 2
    assert s.signal_labels(_bars(dn))[99] == 0
    assert s.signal_labels(_bars(flat))[150] == 1   # no move in 48 bars: timeout -> hold


def test_matches_the_037_cache_label():
    from research.indicator_screen import harvest as H

    c = H.read_cache("BTC/USDT", ["open", "high", "low", "close", "label:tbatr_buy"]).iloc[-6000:].reset_index(drop=True)
    y = NNMT2_LR_RI_TBA.__new__(NNMT2_LR_RI_TBA).signal_labels(c)
    ref = c["label:tbatr_buy"].to_numpy(float)
    ok = np.arange(len(c)) >= 100                          # ATR warm-up of the slice
    ok &= np.arange(len(c)) < len(c) - 48
    exp = np.where(np.isnan(ref), 1, np.where(ref > 0.5, 2, 0))
    assert (y[ok] == exp[ok]).mean() == 1.0


def _key(cls):
    from evaluation.fingerprint import load_config
    from Framework import ModelKey as MK

    cfg = load_config(STRAT / "config" / "config_wf.json")
    k = type(f"{cls.__name__}_k", (cls,), {"MODEL_TRAIN_TIMERANGE": "20210101-20230101", "MODEL_SEED": 1,
                                           "__module__": cls.__module__})
    return MK.locate_for(k, cfg, k.__name__).hash


def test_key_distinct_and_parent_key_kept():
    assert _key(NNMT2_LR_RI_TBA) != _key(NNMT2_LR_RI)
    attrs = getattr(NNMT2_LR_RI_TBA, "MODEL_KEY_ATTRIBUTES")
    assert "SIGNAL_TBATR" in attrs
