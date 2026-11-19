"""058 synthetic tests: label look-ahead self-test, purged windows, per-fold scaler, cell hashing / matrix expansion,
class weights over present classes, and a tiny MLX cell that learns a planted signal (no real data, no freqtrade)."""
import json

import numpy as np
import pandas as pd
import pytest
from research.flh import labels as L
from research.flh.registry import LabelEntry
from research.flh.windows import PairData, fold_data, to_ns


def _ohlc(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    o = np.r_[c[0], c[:-1]]
    d = pd.date_range("2023-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"date": d, "open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999,
                         "close": c, "volume": 1.0})


# ------------------------------------------------------------------ labels
def test_ret_sign_selftest_passes_with_reach_h():
    e = LabelEntry("rs", "class3", 48, fn=L.ret_sign, params={"h": 48}, uses_past=False)
    r = L.selftest(e, _ohlc(), "P")
    assert r["pass"] and r["measured_reach"] == 48


def test_leaky_label_fails():
    def leaky(df, h=48):
        c = df["close"].to_numpy()
        y = np.full(len(c), -1)
        y[: -(h + 5)] = np.where(c[h + 5:] > c[: -(h + 5)], 2, 0)
        return y
    e = LabelEntry("leak", "class3", 48, fn=leaky, uses_past=False)
    assert not L.selftest(e, _ohlc(), "P")["pass"]


def test_ret_sign_matches_mt2drs_definition():
    df = _ohlc(500)
    y = L.ret_sign(df, 48)
    r = np.log(df["close"].to_numpy()[48:] / df["open"].to_numpy()[1:len(df) - 47])
    assert np.array_equal(y[: len(df) - 48], np.where(r > 0, 2, np.where(r < 0, 0, -1)))
    assert (y[len(df) - 48:] == -1).all()


# ------------------------------------------------------------------ windows
def _pairs(k=2, n=6000):
    out = []
    for i in range(k):
        df = _ohlc(n, i)
        X = np.c_[np.log(df.close).diff().fillna(0).to_numpy(), np.random.default_rng(i).normal(size=n)].astype(np.float32)
        y = L.ret_sign(df, 8)
        out.append(PairData(f"P{i}", to_ns(df.date), X, y, np.ones(n, bool)))
    return out


FOLD = {"fold_id": "f01", "train_start": "2023-01-01", "train_end": "2023-02-20", "test_start": "2023-02-21",
        "test_end": "2023-02-25"}


def test_purge_and_roles():
    ps, H, W = _pairs(), 8, 16
    fd = fold_data(ps, FOLD, H, W)
    te0 = pd.Timestamp(FOLD["test_start"], tz="UTC").value
    for p, tr, va, te in zip(ps, fd.rows["train"], fd.rows["val"], fd.rows["test"]):
        ft = int(np.searchsorted(p.date, te0))
        fv = va.min()
        assert (va + H < ft).all() and (tr + H < fv).all()          # no label reaches validation / test
        assert (tr >= W - 1).all() and (te >= W - 1).all()         # full windows only, no zero padding
        assert (p.date[te] >= te0).all()


def test_scaler_fitted_on_training_rows_only():
    from sklearn.preprocessing import RobustScaler

    ps = _pairs()
    fd = fold_data(ps, FOLD, 8, 16)
    fit = np.concatenate([p.X[r] for p, r in zip(ps, fd.rows["train"])])
    assert np.allclose(fd.centre, RobustScaler().fit(fit).center_, atol=1e-6)
    assert pd.Timestamp(fd.fit_end) < pd.Timestamp(FOLD["test_start"], tz="UTC")


def test_window_content():
    ps = _pairs()
    fd = fold_data(ps, FOLD, 8, 16)
    pi, t = fd.windows("test")
    b = fd.batch(pi[:5], t[:5])
    assert b.shape == (5, 16, 2)
    assert np.allclose(b[0], fd.Xs[pi[0]][t[0] - 15: t[0] + 1])


# ------------------------------------------------------------------ cells / recipe
def test_cell_hash_and_matrix(monkeypatch, tmp_path):
    from research.flh import cells as C
    from research.flh import inputs as I

    monkeypatch.setattr(I, "labels_dir", lambda n: tmp_path / f"L{n}")
    monkeypatch.setattr(I, "inputs_dir", lambda n: (tmp_path / f"I{n}", None))
    a = C.Cell("ret_sign_h48", "raw8", 16, "LSTM_RAW")
    assert a.hash() == C.Cell("ret_sign_h48", "raw8", 16, "LSTM_RAW").hash()
    assert a.hash() != C.Cell("ret_sign_h48", "raw8", 64, "LSTM_RAW").hash()
    mf = tmp_path / "m.json"
    mf.write_text(json.dumps({"name": "t", "labels": [{"name": "a"}, {"name": "b"}],
                              "inputs": [{"name": "raw8", "windows": [16, 64]}],
                              "archs": [{"name": "LSTM_RAW", "sizes": ["m", "l"]}],
                              "exclude": [{"label": "b", "window": 64}]}))
    m = C.load_matrix(mf)
    assert len(m.cells) == 2 * 2 * 2 - 2
    assert [c.label for c in m.cells][:4] == ["a"] * 4


def test_class_weights_two_class():
    from research.flh.recipe import class_weights, focal_params

    w = class_weights(np.array([0, 2, 2, 0, 2]))
    assert w[1] == 0 and w[0] > 0 and w[2] > 0
    a, g = focal_params(w, "focal")
    assert a[1] == 0 and np.isfinite(g) and g < 2.0


# ------------------------------------------------------------------ tiny MLX training
@pytest.mark.slow
def test_tiny_mlp_learns_planted_signal(tmp_path):
    from dataclasses import replace

    from research.flh.recipe import PRODUCTION
    from research.flh.train import build_model, predict_test, train_fold
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(3)
    ps = []
    for i in range(2):
        n = 6000
        df = _ohlc(n, i + 10)
        s = rng.normal(size=n).astype(np.float32)
        y = np.where(s > 0.3, 2, np.where(s < -0.3, 0, 1))          # the label is the current input's sign: learnable
        ps.append(PairData(f"P{i}", to_ns(df.date), np.c_[s, rng.normal(size=n)].astype(np.float32),
                           y, np.ones(n, bool)))
    fd = fold_data(ps, FOLD, 8, 4)
    r = replace(PRODUCTION, max_epochs=8, patience=8, lr=3e-3, batch_size=512)
    model = build_model("MLP", "m", 4, 2, seed=1)
    rec = train_fold(model, fd, r, 1, tmp_path / "f")
    p = predict_test(model, fd)
    yt = fd.labels("test")
    assert roc_auc_score(yt == 2, p[:, 2]) > 0.8
    assert (tmp_path / "f" / "weights.safetensors").exists() and rec["best_epoch"] >= 1
    model2 = build_model("MLP", "m", 4, 2, seed=1)
    model2.load_weights(str(tmp_path / "f" / "weights.safetensors"))
    assert np.allclose(predict_test(model2, fd), p, atol=1e-5)                       # replay path reproduces
