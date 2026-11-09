"""044 T006: the leaked width-expansion value reads exactly bar t+24 and nothing later."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "NNNC"))

import NNNC_W_FREE_WX as WX  # noqa: E402


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"bb_width": np.exp(rng.normal(-2.5, 0.4, n))})


def test_value_is_the_log_ratio_minus_log_k():
    df = _frame()
    s = SimpleNamespace(WIDTH_EXPANSION_K=1.3)
    v = WX.width_expansion(s, df)
    bw = df["bb_width"].to_numpy()
    np.testing.assert_allclose(v.iloc[:-24].to_numpy(), np.log(bw[24:] / bw[:-24]) - np.log(1.3))
    assert v.iloc[-24:].isna().all() and v.iloc[:-24].notna().all()


def test_truncation_after_t_plus_24_does_not_change_the_value_at_t():
    df = _frame()
    s = SimpleNamespace(WIDTH_EXPANSION_K=1.0)
    full = WX.width_expansion(s, df)
    for t in (0, 100, 300):
        cut = WX.width_expansion(s, df.iloc[: t + 25])
        assert cut.iloc[t] == full.iloc[t]


def test_registered_with_unit_sigma_and_horizon_24():
    from utils import LeakOracle as LO
    sig = LO.leaked_signal(WX.SIGNAL)
    assert sig.horizon == 24 and sig.sigma_fn is WX.unit_sigma
    assert (WX.unit_sigma(None, _frame(10)) == 1).all()
