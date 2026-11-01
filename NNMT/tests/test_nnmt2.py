"""041 NNMT2 (specs/041-nnmt2-stacked-signal): the per-head LSTM model and its stop-gradient, the strategy's head
declaration, labels' class handling, class weights, model keys, and the inert legacy task columns."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

STRAT = Path(__file__).resolve().parents[2]
for p in (STRAT, STRAT / "NNMT", STRAT / "NNNC", STRAT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from NNMT2_LR_RI import NNMT2_LR_RI  # noqa: E402
from NNMT2Strategy import NNMT2Strategy  # noqa: E402

SPECS = NNMT2Strategy.HEAD_SPECS
VX = [h for h in SPECS if h.startswith("vx")]


def _model(specs=SPECS, F=12, nf=32):
    from NNMT.NNMTClassifierMLX import _NNMTHeadsLSTMModel

    mx.random.seed(0)
    m = _NNMTHeadsLSTMModel(F, nf, specs)
    m.eval()  # dropout off: gradients are deterministic
    return m


def _x(F=12, B=64, S=16):
    return mx.array(np.random.default_rng(1).normal(size=(B, S, F)).astype(np.float32))


def _grads(model, head):
    from mlx.utils import tree_flatten

    x = _x()
    y = mx.array(np.eye(SPECS[head]["classes"], dtype=np.float32)[np.arange(64) % SPECS[head]["classes"]])

    def loss(m):
        p = m(x)[head]
        return -mx.mean(mx.sum(y * mx.log(p + 1e-7), axis=-1))

    g = nn.value_and_grad(model, loss)(model)[1]
    norms = {}
    for k, v in tree_flatten(g):
        i = int(k.split(".")[1])          # lstms.<i>..., lns.<i>..., heads.<i>...
        name = model.head_names[i]
        norms[name] = norms.get(name, 0.0) + float(mx.sum(v * v).item())
    return norms


def test_outputs_follow_head_specs():
    out = _model()(_x())
    assert list(out) == list(SPECS)
    for h, s in SPECS.items():
        assert out[h].shape == (64, s["classes"])
        assert np.allclose(np.asarray(out[h]).sum(axis=-1), 1.0, atol=1e-5)


def test_signal_loss_does_not_reach_the_binary_heads():
    n = _grads(_model(), "signal")
    assert n["signal"] > 0
    assert all(n[h] == 0.0 for h in VX) and n["trading"] == 0.0


@pytest.mark.parametrize("head", ["vx8", "vx192", "trading"])
def test_a_head_loss_trains_only_that_head(head):
    n = _grads(_model(), head)
    assert n[head] > 0
    assert all(v == 0.0 for h, v in n.items() if h != head)


def test_ablation_signal_has_no_stacked_inputs():
    specs = {**SPECS, "signal": {**SPECS["signal"], "inputs": ()}}
    m = _model(specs)
    i = m.head_names.index("signal")
    assert m.heads[i].bottleneck.weight.shape[1] == 32           # in_dim = nf
    assert _model().heads[i].bottleneck.weight.shape[1] == 32 + len(VX)


def test_inputs_must_be_binary_heads():
    from NNMT.NNMTClassifierMLX import _NNMTHeadsLSTMModel

    with pytest.raises(ValueError):
        _NNMTHeadsLSTMModel(12, 32, {**SPECS, "signal": {**SPECS["signal"], "inputs": ("trading",)}})


def test_k_values_equal_stage0():
    k = json.loads((STRAT / "research" / "vx_heads" / "stage0.json").read_text())["k"]
    for h in VX:
        assert SPECS[h]["k"] == k[str(SPECS[h]["horizon"])]


def test_class_weights():
    from NNMTStrategy import NNMTStrategy

    s = NNMT2Strategy.__new__(NNMT2Strategy)
    a = np.array([0, 1, 1, 2, 2, 2, 1])
    assert np.allclose(s.get_class_weights(a, 3), NNMTStrategy.get_class_weights(s, a))
    w = s.get_class_weights(np.array([0, 0, 1]), 2)
    assert w.shape == (2,) and np.isclose(w.sum(), 1.0) and w[1] > w[0]
    labels = {h: np.eye(SPECS[h]["classes"])[np.arange(30) % SPECS[h]["classes"]] for h in SPECS}
    cw = s.get_training_class_weights(labels)
    assert {h: len(v) for h, v in cw.items()} == {h: SPECS[h]["classes"] for h in SPECS}


def test_task_counts_and_weights_cover_every_head():
    s = NNMT2_LR_RI.__new__(NNMT2_LR_RI)
    assert {h: s._task_num_classes(h) for h in SPECS} == {h: v["classes"] for h, v in SPECS.items()}
    assert set(SPECS) <= set(NNMT2_LR_RI._CLASSIFIER_TASK_WEIGHTS)


def test_classifier_overrides_reach_the_classifier():
    from NNMT.NNMTClassifierMLX import NNMTClassifierMLX_LSTM_Heads

    s = NNMT2_LR_RI.__new__(NNMT2_LR_RI)
    clf = s.get_classifier(NNMT2_LR_RI.classifier_type, "SOL/USDT", 16, 12)
    assert isinstance(clf, NNMTClassifierMLX_LSTM_Heads)
    assert clf.task_names == tuple(SPECS) and clf.monitor_key == "val_signal_mcc"
    assert clf.task_classes["vx8"] == 2 and clf.task_target_class["vx8"] == 1 and clf.task_target_class["signal"] == 2
    w = clf._task_weights()
    assert set(w) == set(SPECS) and np.isclose(sum(w.values()), 1.0) and np.isclose(w["trading"], w["signal"])
    assert clf.create_model(16, 12) is not None


def test_gan_augmentation_is_refused():
    from GANs.GANType import GANType

    s = NNMT2_LR_RI.__new__(NNMT2_LR_RI)
    mt = next(g for g in GANType if g.name.startswith("MT_"))
    s.gan_type, s.gan_augment = mt, True
    with pytest.raises(ValueError):
        s.get_classifier(NNMT2_LR_RI.classifier_type, "SOL/USDT", 16, 12)


def test_signal_labels_follow_the_triple_barrier():
    s = NNMT2Strategy.__new__(NNMT2Strategy)
    lab = lambda c: s.signal_labels(pd.DataFrame({"close": np.asarray(c, float)}))  # noqa: E731
    flat = np.full(60, 1.0)
    assert lab(np.r_[100.0, 103.0 * flat])[0] == 2          # +3%, never -2%: buy only
    assert lab(np.r_[100.0, 97.5 * flat])[0] == 0           # -2.5%, never +2%: sell only
    assert lab(np.r_[100.0, 103.0, 97.0 * flat])[0] == 0    # buy (+2% before -5%) AND sell (-2% before +5%): sell wins
    assert lab(np.r_[100.0, 101.0 * flat])[0] == 1          # neither barrier: hold


def _key(cls, **attrs):
    from evaluation.fingerprint import load_config
    from Framework import ModelKey as MK

    cfg = load_config(STRAT / "config" / "config_wf.json")
    k = type(f"{cls.__name__}_k", (cls,), {"MODEL_TRAIN_TIMERANGE": "20210101-20230101", "MODEL_SEED": 1,
                                           "__module__": cls.__module__, **attrs})
    return MK.locate_for(k, cfg, k.__name__)


def test_model_key_is_distinct_and_ignores_post_model_settings():
    from evaluation.fingerprint import load_strategy_class

    mine = _key(NNMT2_LR_RI).hash
    others = {n: _key(load_strategy_class(n)).hash for n in ("NNMT_LR_RI", "NNMT_LR_RI_AH", "NNMT_LR_RI_VX")}
    assert mine not in others.values()
    from freqtrade.strategy import DecimalParameter

    other_thr = _key(NNMT2_LR_RI, prediction_threshold=DecimalParameter(0.5, 0.99, default=0.71, decimals=2,
                                                                          space="buy", load=True)).hash
    assert other_thr == mine


def test_unpinned_base_is_mainline():
    from evaluation.fingerprint import load_config
    from Framework import ModelKey as MK

    r = MK.locate_for(NNMT2_LR_RI, load_config(STRAT / "config" / "config_wf.json"), "NNMT2_LR_RI")
    assert r.kind.startswith("mainline")


def test_legacy_task_columns_are_neutral_and_bailout_is_inert():
    s = NNMT2_LR_RI.__new__(NNMT2_LR_RI)

    class _Clf:
        def predict(self, _t):
            n = 40
            r = np.random.default_rng(0)
            return {h: r.dirichlet(np.ones(v["classes"]), n) for h, v in SPECS.items()}

    s.scale_dataframe = lambda df: df
    s.debug_print = lambda *a, **k: None
    s.dataframeUtils = type("U", (), {"df_to_tensor": staticmethod(lambda df, sl, method=0: np.zeros((40, sl, 3)))})()
    s.seq_len = 16
    preds = s.get_predictions(pd.DataFrame({"close": np.ones(55)}), _Clf())
    for t in ("regime", "risk", "momentum", "flow", "profit"):
        assert set(np.unique(preds[t])) == {1}
    assert set(s._head_probs) == set(SPECS)
    last = {"%profit": 1, "%regime": 1}

    class _T:
        open_date_utc = pd.Timestamp("2024-01-01", tz="UTC")

    # underwater, long enough in the trade: NNMT's bailout fires only on profit LOSS (0) / regime BEAR (0)
    from NNMTStrategy import NNMTStrategy

    assert NNMTStrategy.strategy_custom_exit(s, "SOL/USDT", _T(), pd.Timestamp("2024-01-02", tz="UTC"), 1.0, -0.05, None, last) is None
