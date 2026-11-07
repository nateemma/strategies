"""research/bear2022 fixes (NNMT/_bear_fixes.py): the three rules on synthetic data, and every arm keeps its base's
model key (post-model)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT / "NNMT"), str(STRAT), str(STRAT / "evaluation")]


def test_rolling_cap_is_past_only():
    from _bear_fixes import rolling_cap

    p = np.r_[np.linspace(0, 1, 100), [5.0]]
    cap = rolling_cap(p, 0.10, window=100, min_periods=50)
    assert np.isnan(cap[:50]).all()
    assert np.isclose(cap[100], np.quantile(p[:100], 0.90))  # excludes the bar itself
    p2 = p.copy()
    p2[100] = -5.0
    assert np.allclose(rolling_cap(p2, 0.10, 100, 50)[:101], cap[:101], equal_nan=True)


def test_bear_state():
    from _bear_fixes import bear_state

    up = pd.Series(np.linspace(1, 2, 300))
    assert not bear_state(up, 50)[60:].any()
    down = pd.Series(np.linspace(2, 1, 300))
    b = bear_state(down, 50)
    assert not b[:49].any() and b[60:].all()


def test_high_vol_flags_a_spike_only():
    from _bear_fixes import high_vol

    n = 400
    c = np.full(n, 100.0)
    hi, lo = c + 0.5, c - 0.5
    hi[300:305], lo[300:305] = 110.0, 90.0
    df = pd.DataFrame({"high": hi, "low": lo, "close": c})
    f = high_vol(df, window=200, q=0.9, min_periods=100)
    assert not f[:300].any() and f[300]


def test_crash_state_is_btc_regime_gate_crash_mode():
    import types

    from _bear_fixes import BtcCrashGateMixin as CG, crash_state
    from utils.BtcRegimeGate import BtcRegimeGate

    rng = np.random.default_rng(0)
    n = 1500
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    c[800:900] *= np.linspace(1, 0.8, 100)  # a crash
    dates = pd.date_range("2022-01-01", periods=n, freq="15min", tz="UTC")
    btc = pd.DataFrame({"date": dates, "open": c, "high": c * 1.001, "low": c * 0.999, "close": c, "volume": 1.0})
    g = BtcRegimeGate()
    g.btc_gate_enable, g.btc_gate_mode, g.timeframe = True, "crash", "15m"
    g.config = {"stake_currency": "USDT"}
    g.dp = types.SimpleNamespace(get_pair_dataframe=lambda *a: btc)
    ref = g.add_btc_regime(btc[["date"]].copy())["btcg_favorable"].to_numpy() == 0
    assert (g.btc_gate_ema_len, g.btc_crash_lookback, g.btc_crash_drop) == (CG.CG_EMA_LEN, CG.CG_LOOKBACK, CG.CG_DROP)
    mine = crash_state(btc["close"], CG.CG_EMA_LEN, CG.CG_LOOKBACK, CG.CG_DROP)
    assert mine.any() and (mine == ref).all()


def test_rate_scale_and_seed_rates():
    from _bear_fixes import RATES, RateCapMixin
    import json

    rates = json.loads(RATES.read_text())
    tr = "20210101-20230101"
    a = type("A", (RateCapMixin,), {"MODEL_TRAIN_TIMERANGE": tr, "MODEL_SEED": 1})()
    h = type("H", (RateCapMixin,), {"MODEL_TRAIN_TIMERANGE": tr, "MODEL_SEED": 1, "RC_RATE_SCALE": 0.5})()
    assert a._rc_rate() == rates["rates"][tr]["rate"] and np.isclose(h._rc_rate(), 0.5 * a._rc_rate())
    s2 = type("S", (RateCapMixin,), {"MODEL_TRAIN_TIMERANGE": tr, "MODEL_SEED": 2})()
    if "rates_s2" in rates:
        assert s2._rc_rate() == rates["rates_s2"][tr]["rate"]
    else:
        import pytest

        with pytest.raises(KeyError):
            s2._rc_rate()


def test_keys_unchanged():
    from evaluation.fingerprint import load_config
    from Framework import ModelKey as MK
    from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT as B
    from NNMT2_LR_RI_TBA_BT_Y22 import NNMT2_LR_RI_TBA_BT_Y22 as BY

    cfg = load_config(STRAT / "config" / "config_wf.json")

    def key(cls, tr):
        k = type(f"{cls.__name__}_k", (cls,), {"MODEL_TRAIN_TIMERANGE": tr, "MODEL_SEED": 1, "__module__": cls.__module__})
        return MK.locate_for(k, cfg, k.__name__).hash

    import importlib

    for arm in ("RC", "BG", "HV", "RCBG", "RCBGHV", "RCH", "RCCG", "E12", "RC_E12", "XR", "XR1"):
        for base, sfx, tr in ((B, "", "20210101-20230101"), (BY, "_Y22", "20230102-20260907")):
            name = f"NNMT2_LR_RI_TBA_BT_{arm}{sfx}"
            cls = getattr(importlib.import_module(name), name)
            assert key(cls, tr) == key(base, tr), name


def test_mean_classifier_averages_every_head():
    from _bear_fixes import _MeanClassifier

    class M:
        def __init__(self, v):
            self.v = v

        def predict(self, _x):
            return {"trading": np.full((3, 2), self.v), "signal": np.full((3, 3), 2 * self.v)}

    out = _MeanClassifier([M(0.2), M(0.6)]).predict(None)
    assert np.allclose(out["trading"], 0.4) and np.allclose(out["signal"], 0.8)


def test_ensemble_member_is_the_seed2_model():
    """The seed-2 member SeedEnsembleMixin locates for a seed-1 fold class = the weights MT2B_fNN_s2 trained."""
    from evaluation.fingerprint import load_config
    from Framework import ModelKey as MK
    from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT as B
    from NNMT2_LR_RI_TBA_BT_RC_E12 import NNMT2_LR_RI_TBA_BT_RC_E12 as A

    cfg = load_config(STRAT / "config" / "config_wf.json")
    tr = "20210101-20230101"
    arm = type("MT2BRCE12_f00", (A,), {"MODEL_TRAIN_TIMERANGE": tr, "MODEL_SEED": 1, "__module__": A.__module__})
    k = type("MT2BRCE12_f00_ens2", (arm,), {"MODEL_SEED": 2, "__module__": A.__module__})
    ref = type("MT2B_f00_s2", (B,), {"MODEL_TRAIN_TIMERANGE": tr, "MODEL_SEED": 2, "__module__": B.__module__})
    s1 = type("MT2B_f00", (B,), {"MODEL_TRAIN_TIMERANGE": tr, "MODEL_SEED": 1, "__module__": B.__module__})
    try:
        want = MK.locate_for(ref, cfg, ref.__name__)
    except MK.ModelMissing:
        import pytest

        pytest.skip("no seed-2 weights on this machine")
    got = MK.locate_for(k, cfg, k.__name__)
    assert got.path == want.path and got.kind not in ("absent", "mainline-absent")
    assert MK.locate_for(s1, cfg, s1.__name__).path != got.path
