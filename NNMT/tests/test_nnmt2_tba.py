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


# --- NNMT2_LR_RI_TBA_BT: binary trading head (trade = buy or sell) fed into the signal head

def test_bt_trading_label_and_specs():
    from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT as BT

    s = BT.__new__(BT)
    assert s.trading_labels(np.array([0, 1, 2, 1, 0])).tolist() == [1, 0, 1, 0, 1]
    assert BT.HEAD_SPECS["trading"]["classes"] == 2 and BT.HEAD_SPECS["signal"]["inputs"][-1] == "trading"
    assert NNMT2_LR_RI.HEAD_SPECS["trading"]["classes"] == 3                     # parent untouched
    assert "trading" not in NNMT2_LR_RI.HEAD_SPECS["signal"]["inputs"]


def test_bt_signal_loss_does_not_reach_the_trading_head():
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from NNMT.NNMTClassifierMLX import _NNMTHeadsLSTMModel
    from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT as BT

    mx.random.seed(0)
    m = _NNMTHeadsLSTMModel(12, 32, BT.HEAD_SPECS)
    m.eval()
    i = m.head_names.index("signal")
    assert m.heads[i].bottleneck.weight.shape[1] == 32 + 6
    x = mx.array(np.random.default_rng(1).normal(size=(64, 16, 12)).astype(np.float32))
    y = mx.array(np.eye(3, dtype=np.float32)[np.arange(64) % 3])
    g = nn.value_and_grad(m, lambda mm: -mx.mean(mx.sum(y * mx.log(mm(x)["signal"] + 1e-7), axis=-1)))(m)[1]
    norms = {}
    for k, v in tree_flatten(g):
        h = m.head_names[int(k.split(".")[1])]
        norms[h] = norms.get(h, 0.0) + float(mx.sum(v * v).item())
    assert norms["signal"] > 0 and all(v == 0.0 for h, v in norms.items() if h != "signal")


def test_bt_entries_from_p_trade():
    from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT as BT

    s = BT.__new__(BT)
    s.print_probability_stats = lambda *a, **k: None
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]])
    assert s._trading_actions(p, 0.5).tolist() == [1, 2, 2]


def test_bt_key_distinct_and_nnmt2_key_unchanged():
    from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT as BT

    assert _key(BT) not in (_key(NNMT2_LR_RI_TBA), _key(NNMT2_LR_RI))
    assert _key(NNMT2_LR_RI) == "a71a670e4443c0c5"      # MT2's trained weights stay found


# --- NNMT2_LR_RI_TBA_BT_DIR: direction-only signal head (up / down; timeouts masked out of the loss)

def test_dir_labels_mask_timeouts():
    from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR as D

    s = D.__new__(D)
    rng = np.random.default_rng(0)
    base = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, 200)))
    up = np.r_[base[:100], base[99] * np.linspace(1, 1.05, 10), np.full(100, base[99] * 1.05)]
    dn = np.r_[base[:100], base[99] * np.linspace(1, 0.95, 10), np.full(100, base[99] * 0.95)]
    flat = np.r_[base[:100], np.full(110, base[99])]
    assert s.signal_labels(_bars(up))[99] == 1
    assert s.signal_labels(_bars(dn))[99] == 0
    assert s.signal_labels(_bars(flat))[150] == -1
    assert D.HEAD_SPECS["signal"]["classes"] == 2 and D.HEAD_SPECS["signal"]["inputs"][-1] == "trading"


def test_dir_matches_the_037_cache_label():
    from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR as D
    from research.indicator_screen import harvest as H

    c = H.read_cache("SOL/USDT", ["open", "high", "low", "close", "label:tbatr_buy"]).iloc[-6000:].reset_index(drop=True)
    y = D.__new__(D).signal_labels(c)
    ref = c["label:tbatr_buy"].to_numpy(float)
    ok = (np.arange(len(c)) >= 100) & (np.arange(len(c)) < len(c) - 48)
    exp = np.where(np.isnan(ref), -1, np.where(ref > 0.5, 1, 0))
    assert (y[ok] == exp[ok]).mean() == 1.0


def test_dir_masked_rows_carry_no_weight():
    from _regime_state import _MaskedOneHot
    from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR as D

    s = D.__new__(D)
    y = np.array([1, -1, 0, 1, -1, 1])
    assert np.allclose(s.get_class_weights(y, 2), s.get_class_weights(np.array([1, 0, 1, 1]), 2))
    oh = _MaskedOneHot.__new__(_MaskedOneHot).one_hot_encode(y, 2)
    assert oh[1].sum() == 0 and oh[4].sum() == 0 and oh[0, 1] == 1 and oh[2, 0] == 1
    s.class_weights = {}
    w = s.get_training_class_weights({"signal": oh})
    assert np.allclose(w["signal"], s.get_class_weights(np.array([1, 0, 1, 1]), 2))


def test_dir_key_distinct_and_others_unchanged():
    from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT as BT
    from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR as D

    assert _key(D) not in (_key(BT), _key(NNMT2_LR_RI_TBA), _key(NNMT2_LR_RI))
    assert _key(BT) == "d758d60b5819892e" and _key(NNMT2_LR_RI) == "a71a670e4443c0c5"


def test_dir_model_builds_two_class_signal():
    import mlx.core as mx

    from NNMT.NNMTClassifierMLX import _NNMTHeadsLSTMModel
    from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR as D

    mx.random.seed(0)
    m = _NNMTHeadsLSTMModel(12, 32, D.HEAD_SPECS)
    m.eval()
    i = m.head_names.index("signal")
    assert m.heads[i].bottleneck.weight.shape[1] == 32 + 6
    out = m(mx.array(np.zeros((4, 16, 12), np.float32)))
    assert out["signal"].shape == (4, 2)


# --- NNMT2_LR_RI_TBA_DIR: direction-only signal head on MT2A (no trading input)

def test_tdir_labels_and_specs_match_mt2d_without_trading_input():
    from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR as D
    from NNMT2_LR_RI_TBA_DIR import NNMT2_LR_RI_TBA_DIR as E

    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, 3000)))
    b = _bars(close)
    assert (E.__new__(E).signal_labels(b) == D.__new__(D).signal_labels(b)).all()
    assert E.HEAD_SPECS["signal"]["classes"] == 2
    assert E.HEAD_SPECS["signal"]["inputs"] == NNMT2_LR_RI_TBA.HEAD_SPECS["signal"]["inputs"]
    assert "trading" not in E.HEAD_SPECS["signal"]["inputs"]
    assert E.HEAD_SPECS["trading"] == NNMT2_LR_RI_TBA.HEAD_SPECS["trading"]


def test_tdir_masked_rows_carry_no_weight():
    from _regime_state import _MaskedOneHot
    from NNMT2_LR_RI_TBA_DIR import NNMT2_LR_RI_TBA_DIR as E

    s = E.__new__(E)
    y = np.array([1, -1, 0, 1, -1, 1])
    assert np.allclose(s.get_class_weights(y, 2), s.get_class_weights(np.array([1, 0, 1, 1]), 2))
    oh = _MaskedOneHot.__new__(_MaskedOneHot).one_hot_encode(y, 2)
    s.class_weights = {}
    w = s.get_training_class_weights({"signal": oh})
    assert np.allclose(w["signal"], s.get_class_weights(np.array([1, 0, 1, 1]), 2))


def test_tdir_key_distinct_and_others_unchanged():
    from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT as BT
    from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR as D
    from NNMT2_LR_RI_TBA_DIR import NNMT2_LR_RI_TBA_DIR as E

    assert _key(E) not in (_key(D), _key(BT), _key(NNMT2_LR_RI_TBA), _key(NNMT2_LR_RI))
    assert _key(D) == "5ee9ab71c607abe6" and _key(BT) == "d758d60b5819892e" and _key(NNMT2_LR_RI) == "a71a670e4443c0c5"


def test_tdir_model_builds_two_class_signal():
    import mlx.core as mx

    from NNMT.NNMTClassifierMLX import _NNMTHeadsLSTMModel
    from NNMT2_LR_RI_TBA_DIR import NNMT2_LR_RI_TBA_DIR as E

    mx.random.seed(0)
    m = _NNMTHeadsLSTMModel(12, 32, E.HEAD_SPECS)
    m.eval()
    i = m.head_names.index("signal")
    assert m.heads[i].bottleneck.weight.shape[1] == 32 + 5
    out = m(mx.array(np.zeros((4, 16, 12), np.float32)))
    assert out["signal"].shape == (4, 2) and out["trading"].shape == (4, 3)


# --- NNMT2_LR_RI_TBE (MT2T): triple-barrier entries from a hit head x the direction-only head

def test_tbe_hit_label_is_up_or_down():
    from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR as D
    from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE as T

    rng = np.random.default_rng(2)
    b = _bars(100 * np.exp(np.cumsum(rng.normal(0, 0.004, 3000))))
    hit, d = T.__new__(T).hit_labels(b), D.__new__(D).signal_labels(b)
    assert (hit == (d != -1)).all() and 0.2 < hit.mean() < 0.98


def test_tbe_specs_entries_from_barrier_heads_only():
    from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT as BT
    from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE as T

    vx = ("vx8", "vx16", "vx48", "vx96", "vx192")
    from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR as D

    assert T.HEAD_SPECS["hit"]["inputs"] == vx and "trading" not in T.HEAD_SPECS["hit"]["inputs"]
    assert T.HEAD_SPECS["signal"] == D.HEAD_SPECS["signal"] and T.HEAD_SPECS["signal"]["inputs"] == (*vx, "trading")
    assert T.HEAD_SPECS["trading"] == BT.HEAD_SPECS["trading"]
    assert list(T.HEAD_SPECS)[-2:] == ["hit", "signal"]
    s = T.__new__(T)
    s.print_probability_stats = lambda *a, **k: None
    s._head_probs = {"hit": np.array([[0.1, 0.9], [0.5, 0.5], [0.2, 0.8]]),
                     "signal": np.array([[0.3, 0.7], [0.0, 1.0], [0.6, 0.4]])}
    trading = np.array([[0.0, 1.0]] * 3)  # p(trade) = 1 everywhere: must not matter
    assert list(s._trading_actions(trading, 0.6)) == [2, 1, 1]  # 0.63 / 0.50 / 0.32


def test_tbe_training_labels_add_hit_and_keep_the_rest(monkeypatch):
    from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR as D
    from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE as T

    rng = np.random.default_rng(3)
    b = _bars(100 * np.exp(np.cumsum(rng.normal(0, 0.004, 1500))))
    base = {"trading": np.ones(1400, int)}
    monkeypatch.setattr("NNMT2Strategy.NNMTStrategy.get_training_labels", lambda self, df: dict(base))
    out = {}
    for cls in (D, T):
        s = cls.__new__(cls)
        s.dataframeUtils = None
        s.dbg_curr_df = b.copy()
        out[cls.__name__] = s.get_training_labels(b.copy())
    t, d = out["NNMT2_LR_RI_TBE"], out["NNMT2_LR_RI_TBA_BT_DIR"]
    assert list(t) == list(T.HEAD_SPECS)
    assert all((np.asarray(t[h]) == np.asarray(d[h])).all() for h in d)
    assert (t["hit"] == T.__new__(T).hit_labels(b.iloc[100:].reset_index(drop=True))).all()
    assert "HEAD_SPECS" not in T.__new__(T).__dict__


def test_tbe_key_distinct_and_others_unchanged():
    from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR as D
    from NNMT2_LR_RI_TBA_DIR import NNMT2_LR_RI_TBA_DIR as E
    from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE as T

    assert _key(T) not in (_key(D), _key(E), _key(NNMT2_LR_RI_TBA), _key(NNMT2_LR_RI))
    assert _key(D) == "5ee9ab71c607abe6" and _key(E) == "d9c1e1d738452a30"


def test_tbe_model_builds():
    import mlx.core as mx

    from NNMT.NNMTClassifierMLX import _NNMTHeadsLSTMModel
    from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE as T

    mx.random.seed(0)
    m = _NNMTHeadsLSTMModel(12, 32, T.HEAD_SPECS)
    m.eval()
    assert m.heads[m.head_names.index("hit")].bottleneck.weight.shape[1] == 32 + 5
    assert m.heads[m.head_names.index("signal")].bottleneck.weight.shape[1] == 32 + 6
    out = m(mx.array(np.zeros((4, 16, 12), np.float32)))
    assert out["hit"].shape == (4, 2) and out["signal"].shape == (4, 2) and out["trading"].shape == (4, 2)


# --- vx48 veto arms (research/nnmt2/vx_veto)

def test_vx_veto_score_is_one_minus_p_move_aligned_to_the_end():
    from NNMT2_LR_RI_TBA_BT_VXV import NNMT2_LR_RI_TBA_BT_VXV as V

    s = V.__new__(V)
    s._head_probs = {"vx48": np.array([[0.9, 0.1], [0.3, 0.7], [0.6, 0.4]])}
    out = s._veto_score(pd.DataFrame({"x": range(5)}))
    assert np.isnan(out[:2]).all() and np.allclose(out[2:], [0.9, 0.3, 0.6])
    s._head_probs = {"vx48": np.array([[0.5, 0.5]] * 7)}
    assert np.allclose(s._veto_score(pd.DataFrame({"x": range(4)})), 0.5)


def test_vx_veto_keys_equal_their_bases():
    from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT as BT
    from NNMT2_LR_RI_TBA_BT_VXV import NNMT2_LR_RI_TBA_BT_VXV as BV
    from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE as T
    from NNMT2_LR_RI_TBE_VXV import NNMT2_LR_RI_TBE_VXV as TV

    assert _key(BV) == _key(BT) == "d758d60b5819892e" and _key(TV) == _key(T) == "a7607db71629789a"


# --- barrier exits (research/nnmt2/mt2tx)

class _Trade:
    def __init__(self, open_date):
        self.id, self.pair, self.open_date_utc = 1, "X/USDT", open_date


class _DP:
    def __init__(self, df):
        self.df = df

    def get_analyzed_dataframe(self, pair, timeframe):
        return self.df, None


def _bx_frame(path):
    d = _bars(path)
    d["date"] = pd.date_range("2024-01-01", periods=len(d), freq="15min", tz="UTC")
    return d


def _bx_exit(s, d, signal_i, last_i):
    s.dp = _DP(d.iloc[: last_i + 1])
    return s.custom_exit("X/USDT", _Trade(d["date"].iloc[signal_i] + pd.Timedelta("15min")), None, 0, 0)


def test_bx_exits_match_the_label_barriers():
    from Framework import TrainingSignals as TS
    from NNMT2_LR_RI_TBE_BX import NNMT2_LR_RI_TBE_BX as X

    rng = np.random.default_rng(0)
    base = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, 200)))
    up = _bx_frame(np.r_[base[:100], base[99] * np.linspace(1, 1.05, 10), np.full(100, base[99] * 1.05)])
    w = 4 * TS._atr(up.iloc[:100])[-1] / up["close"].iloc[99]
    first = 100 + int(np.argmax(up["close"].to_numpy()[100:] >= up["close"].iloc[99] * (1 + w)))
    s = X.__new__(X)
    assert _bx_exit(s, up, 99, first - 1) is None and _bx_exit(X.__new__(X), up, 99, first) == "barrier_up"
    dn = _bx_frame(np.r_[base[:100], base[99] * np.linspace(1, 0.95, 10), np.full(100, base[99] * 0.95)])
    assert _bx_exit(X.__new__(X), dn, 99, 110) == "barrier_down"
    flat = _bx_frame(np.r_[base[:100], np.full(110, base[99])])
    assert _bx_exit(X.__new__(X), flat, 99, 146) is None and _bx_exit(X.__new__(X), flat, 99, 147) == "barrier_time"


def test_bx_other_exits_off_and_keys_equal_their_bases():
    from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT as BT
    from NNMT2_LR_RI_TBA_BT_BX import NNMT2_LR_RI_TBA_BT_BX as BX
    from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE as T
    from NNMT2_LR_RI_TBE_BX import NNMT2_LR_RI_TBE_BX as TX

    for x, b in ((TX, T), (BX, BT)):
        assert x.sell_params["enable_exit_signal"] is False and b.sell_params["enable_exit_signal"] is True
        assert {k: v for k, v in x.sell_params.items() if k != "enable_exit_signal"} == \
               {k: v for k, v in b.sell_params.items() if k != "enable_exit_signal"}
        assert x.buy_params == b.buy_params and x.minimal_roi == {"0": 100.0}
    s = TX.__new__(TX)
    assert s.confirm_trade_exit("X/USDT", None, "market", 1, 1, "gtc", "barrier_down", None)
    assert _key(BX) == _key(BT) == "d758d60b5819892e" and _key(TX) == _key(T) == "a7607db71629789a"


# --- EV-ranked entries (research/nnmt2/mt2tev)

def test_ev_entries_rank_by_expected_value_aligned_to_the_end():
    from Framework import TrainingSignals as TS
    from NNMT2_LR_RI_TBE_EV import NNMT2_LR_RI_TBE_EV as X

    rng = np.random.default_rng(1)
    d = _bars(100 * np.exp(np.cumsum(rng.normal(0, 0.003, 60))))
    s = X.__new__(X)
    s._ev_frame = d
    p_hit, p_up = np.full(10, 0.9), np.linspace(0.3, 0.9, 10)
    s._head_probs = {"hit": np.c_[1 - p_hit, p_hit], "signal": np.c_[1 - p_up, p_up]}
    w = 4 * TS._atr(d) / d["close"].to_numpy()
    want = 0.9 * w[-10:] * (2 * p_up - 1) - 0.002
    assert np.allclose(s._ev_score(10), want)
    acts = s._trading_actions(np.zeros((10, 2)), 0.0)
    assert ((acts == 2) == (want >= 0)).all() and (acts[:3] == 1).all()


def test_ev_key_equals_mt2t_and_barrier_exits_on():
    from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE as T
    from NNMT2_LR_RI_TBE_EV import NNMT2_LR_RI_TBE_EV as X

    assert _key(X) == _key(T) == "a7607db71629789a"
    assert X.sell_params["enable_exit_signal"] is False and X.minimal_roi == {"0": 100.0}


# --- NNMT2_LR_RI_TBF (MT2F): MT2T on a floored barrier, max(2%, 4 x ATR14/close) (research/nnmt2/mt2f)

def _brute_first(close, w, horizon=48):
    up, dn = np.zeros(len(close), bool), np.zeros(len(close), bool)
    for t in range(len(close) - 1):
        fut = close[t + 1: t + horizon + 1]
        u = np.flatnonzero(fut >= close[t] * (1 + w[t]))
        d = np.flatnonzero(fut <= close[t] * (1 - w[t]))
        iu, idn = (u[0] if len(u) else 10**9), (d[0] if len(d) else 10**9)
        up[t], dn[t] = iu < idn, idn < iu
    return up, dn


def test_tbf_labels_follow_the_floored_barrier():
    from Framework import TrainingSignals as TS
    from NNMT2_LR_RI_TBF import NNMT2_LR_RI_TBF as F

    rng = np.random.default_rng(4)
    b = _bars(100 * np.exp(np.cumsum(np.r_[rng.normal(0, 0.002, 750), rng.normal(0, 0.008, 750)])))  # calm, then wild
    c = b["close"].to_numpy()
    w = np.maximum(0.02, 4 * TS._atr(b) / c)
    assert 0.2 < (w == 0.02).mean() < 0.98                     # the floor binds on some bars, not all
    up, dn = _brute_first(c, w)
    s = F.__new__(F)
    y, hit = s.signal_labels(b), s.hit_labels(b)
    assert (hit == (up | dn)).all() and (y[up] == 1).all() and (y[dn] == 0).all() and (y[~(up | dn)] == -1).all()
    # a 1.5% move in a calm market: MT2T's barrier (~1%) is hit, MT2F's 2% floor is not
    from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE as T

    base = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, 200)))
    small = _bars(np.r_[base[:100], base[99] * np.linspace(1, 1.015, 10), np.full(100, base[99] * 1.015)])
    assert T.__new__(T).hit_labels(small)[99] == 1 and s.hit_labels(small)[99] == 0


def test_tbf_keys_distinct_and_arms_share_it():
    from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE as T
    from NNMT2_LR_RI_TBF import NNMT2_LR_RI_TBF as F
    from NNMT2_LR_RI_TBF_EV import NNMT2_LR_RI_TBF_EV as FEV
    from NNMT2_LR_RI_TBF_EVO import NNMT2_LR_RI_TBF_EVO as FEVO

    assert _key(T) == "a7607db71629789a" and _key(F) != _key(T)
    assert _key(FEV) == _key(FEVO) == _key(F)
    assert F.HEAD_SPECS == T.HEAD_SPECS and F.SIGNAL_TBATR == {"horizon": 48, "atr_scale": 4.0, "floor": 0.02}
    assert FEV.sell_params["enable_exit_signal"] is False and FEVO.sell_params == F.sell_params


def test_tbf_ev_and_barrier_exits_use_the_floor():
    from Framework import TrainingSignals as TS
    from NNMT2_LR_RI_TBF_EV import NNMT2_LR_RI_TBF_EV as X

    rng = np.random.default_rng(1)
    d = _bars(100 * np.exp(np.cumsum(rng.normal(0, 0.001, 60))))
    s = X.__new__(X)
    s._ev_frame = d
    p_hit, p_up = np.full(10, 0.9), np.linspace(0.3, 0.9, 10)
    s._head_probs = {"hit": np.c_[1 - p_hit, p_hit], "signal": np.c_[1 - p_up, p_up]}
    w = np.maximum(0.02, 4 * TS._atr(d) / d["close"].to_numpy())
    assert (w[-10:] == 0.02).all() and np.allclose(s._ev_score(10), 0.9 * 0.02 * (2 * p_up - 1) - 0.002)
    base = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, 200)))
    up = _bx_frame(np.r_[base[:100], base[99] * np.linspace(1, 1.03, 10), np.full(100, base[99] * 1.03)])
    first = 100 + int(np.argmax(up["close"].to_numpy()[100:] >= up["close"].iloc[99] * 1.02))
    assert _bx_exit(X.__new__(X), up, 99, first - 1) is None and _bx_exit(X.__new__(X), up, 99, first) == "barrier_up"


# --- NNMT2_LR_RI_TBW (MT2W): MT2T with the direction loss weighted by barrier size (research/nnmt2/mt2w)

def test_tbw_bucket_rides_with_the_labels(monkeypatch):
    from Framework import TrainingSignals as TS
    from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE as T
    from NNMT2_LR_RI_TBW import NNMT2_LR_RI_TBW as W, SIGW_KEY

    rng = np.random.default_rng(5)
    b = _bars(100 * np.exp(np.cumsum(np.r_[rng.normal(0, 0.002, 750), rng.normal(0, 0.008, 750)])))
    base = {"trading": np.ones(1400, int)}
    monkeypatch.setattr("NNMT2Strategy.NNMTStrategy.get_training_labels", lambda self, df: dict(base))
    out = {}
    for cls in (T, W):
        s = cls.__new__(cls)
        s.dataframeUtils = None
        s.dbg_curr_df = b.copy()
        out[cls] = s.get_training_labels(b.copy())
    assert set(out[W]) == set(out[T]) | {SIGW_KEY}
    assert all((np.asarray(out[W][h]) == np.asarray(out[T][h])).all() for h in out[T])
    w = 4 * TS._atr(b) / b["close"].to_numpy()
    want = np.clip(np.round(8 * np.log2(w / 0.02)), -16, 15).astype(int) + 16
    assert (out[W][SIGW_KEY] == want[100:]).all() and len(np.unique(out[W][SIGW_KEY])) > 8
    assert W.__new__(W)._task_num_classes(SIGW_KEY) == 32 and W.__new__(W)._task_num_classes("hit") == 2


def test_tbw_prepare_decodes_normalised_row_weights(monkeypatch):
    from NNMT2_LR_RI_TBW import NNMT2_LR_RI_TBW as W, ROW_WEIGHT_KEY, SIGW_KEY

    rng = np.random.default_rng(6)
    bt, be = rng.integers(0, 32, 300), rng.integers(0, 32, 100)
    sig = np.eye(2, dtype=np.float32)[rng.integers(0, 2, 300)]
    sig[::4] = 0.0                                              # timeouts: masked rows
    ytr = {"signal": sig, SIGW_KEY: np.eye(32, dtype=np.float32)[bt]}
    yte = {"signal": np.eye(2, dtype=np.float32)[rng.integers(0, 2, 100)], SIGW_KEY: np.eye(32, dtype=np.float32)[be]}
    monkeypatch.setattr("NNMT2Strategy.NNMTStrategy.prepare_training_data",
                        lambda self, d, l, norm=True, pair_names=None: ("tr", "te", ytr, yte, None))
    tr, te, a, b, w = W.__new__(W).prepare_training_data([], [])
    assert SIGW_KEY not in a and SIGW_KEY not in b and (tr, te, w) == ("tr", "te", None)
    hit = sig.sum(axis=1) > 0
    raw = 2.0 ** ((bt - 16) / 8)
    assert np.allclose(a[ROW_WEIGHT_KEY], raw / raw[hit].mean()) and np.isclose(a[ROW_WEIGHT_KEY][hit].mean(), 1.0)
    assert np.allclose(b[ROW_WEIGHT_KEY], 2.0 ** ((be - 16) / 8) / raw[hit].mean())


def test_tbw_keys_distinct_and_arms_share_it():
    from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE as T
    from NNMT2_LR_RI_TBF import NNMT2_LR_RI_TBF as F
    from NNMT2_LR_RI_TBW import NNMT2_LR_RI_TBW as W
    from NNMT2_LR_RI_TBW_EV import NNMT2_LR_RI_TBW_EV as WEV
    from NNMT2_LR_RI_TBW_EVO import NNMT2_LR_RI_TBW_EVO as WEVO

    assert _key(T) == "a7607db71629789a" and _key(W) not in (_key(T), _key(F))
    assert _key(WEV) == _key(WEVO) == _key(W)
    assert W.HEAD_SPECS == T.HEAD_SPECS and W.SIGNAL_TBATR == T.SIGNAL_TBATR


# --- mt2wfix: the early-gap fixes on MT2W's weights (EV barrier cap, volatility-spike gate)

def test_wfix_cap_and_spike_gate():
    from Framework import TrainingSignals as TS
    from NNMT2_LR_RI_TBE_EV import NNMT2_LR_RI_TBE_EV as X, spike_mask
    from NNMT2_LR_RI_TBW_EVC import NNMT2_LR_RI_TBW_EVC as C
    from NNMT2_LR_RI_TBW_EVS import NNMT2_LR_RI_TBW_EVS as S

    rng = np.random.default_rng(7)
    d = _bars(100 * np.exp(np.cumsum(np.r_[rng.normal(0, 0.002, 800), rng.normal(0, 0.012, 100)])))  # calm, then a spike
    n = 200  # the last 100 calm bars + the 100 spike bars
    p_hit, p_up = np.full(n, 0.9), np.full(n, 0.7)
    probs = {"hit": np.c_[1 - p_hit, p_hit], "signal": np.c_[1 - p_up, p_up]}
    w = 4 * TS._atr(d) / d["close"].to_numpy()
    for cls, ww in ((X, w), (C, np.minimum(w, 0.03))):
        s = cls.__new__(cls)
        s._ev_frame, s._head_probs = d, probs
        assert np.allclose(s._ev_score(n), 0.9 * ww[-n:] * 0.4 - 0.002)
    assert (w[-100:] > 0.03).any() and X.EV_W_CAP is None and X.EV_SPIKE is None
    m = spike_mask(d, 672, 0.9)
    assert not m[:672].any() and m[800:].any()                 # no veto until the window is full; the spike is vetoed
    s = S.__new__(S)
    s._ev_frame, s._head_probs = d, probs
    acts = s._trading_actions(np.zeros((n, 2)), -1.0)       # every bar passes the EV test: only the gate acts
    assert ((acts == 1) == m[-n:]).all() and (acts == 2).any() and (acts == 1).any()


def test_wfix_keys_equal_mt2w():
    from NNMT2_LR_RI_TBW import NNMT2_LR_RI_TBW as W
    from NNMT2_LR_RI_TBW_EVC import NNMT2_LR_RI_TBW_EVC as C
    from NNMT2_LR_RI_TBW_EVS import NNMT2_LR_RI_TBW_EVS as S

    assert _key(C) == _key(S) == _key(W) and C.EV_W_CAP == 0.03 and S.EV_SPIKE == {"window": 672, "q": 0.9}
    assert C.sell_params == W.sell_params == S.sell_params
