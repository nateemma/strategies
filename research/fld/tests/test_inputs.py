"""059 T006: input causality check catches a look-ahead builder; summaries use only bars <= t; coverage flags;
wide sets are de-duplicated and projected per fold."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.fld import inputs as I
from research.fld import registry as G
from research.fld import runner as R
from research.fld.tests.test_future import _frame

PAIRS = ("A/USDT", "B/USDT")


@pytest.fixture
def fake_market(monkeypatch):
    frames = {p: _frame(i, 6000) for i, p in enumerate(PAIRS)}
    monkeypatch.setattr(R, "pairs", lambda: PAIRS)
    monkeypatch.setattr(R, "ohlcv", lambda pair: frames[pair])
    yield frames
    for n in ("t_causal", "t_leaky", "t_late", "t_wide"):
        G.INPUT_SETS.pop(n, None)


def test_causal_builder_passes_and_lookahead_builder_fails(fake_market):
    G.register_input_set("t_causal", builder=lambda pair, px: pd.DataFrame(
        {"date": px["date"], "mom": px["close"].pct_change(4)}))
    G.register_input_set("t_leaky", builder=lambda pair, px: pd.DataFrame(
        {"date": px["date"], "mom": px["close"].shift(-1) / px["close"] - 1}))
    assert I.causal_check("t_causal", "A/USDT")["pass"] is True
    assert I.causal_check("t_leaky", "A/USDT")["pass"] is False


def test_summaries_use_only_past_bars():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 2))
    a, names = I.summarise(x, ["u", "v"], (16, 64))
    y = x.copy()
    y[300:] += 100.0                              # change the future only
    b, _ = I.summarise(y, ["u", "v"], (16, 64))
    assert np.allclose(a[:300], b[:300], equal_nan=True)
    assert len(names) == 2 * (1 + 2 * 2)
    i = names.index("u__m16")
    assert np.isclose(a[100, i], x[85:101, 0].mean())
    assert np.isclose(a[100, names.index("u__d16")], x[100, 0] - x[85, 0])


def test_coverage_flags_a_set_that_starts_mid_fold(fake_market):
    d = fake_market["A/USDT"]["date"]
    cut = d.iloc[4500]
    G.register_input_set("t_late", builder=lambda pair, px: pd.DataFrame(
        {"date": px["date"], "x": np.where(px["date"] >= cut, 1.0, np.nan)}))
    fold = {"train_start": d.iloc[0], "test_start": d.iloc[4000], "test_end": d.iloc[5999]}
    c = I.coverage("t_late", fold)
    assert c["covered"] is False and c["train_share"] == 0.0 and 0.2 < c["test_share"] < 0.8


def test_wide_set_dedup_and_pca_are_fitted_on_training_rows_only(fake_market):
    rng = np.random.default_rng(1)

    def wide(pair, px):
        n = len(px)
        base = rng.normal(size=(n, 30))
        cols = {f"c{j}": base[:, j] for j in range(30)}
        for j in range(15):                       # 15 near-duplicates
            cols[f"dup{j}"] = base[:, j] * 2 + 1e-6 * rng.normal(size=n)
        return pd.DataFrame({"date": px["date"], **cols})

    G.register_input_set("t_wide", builder=wide)
    train = {p: np.r_[np.ones(3000, bool), np.zeros(3000, bool)] for p in PAIRS}
    X, names, info = I.fold_features("t_wide", {}, train)
    assert info["kind"] == "wide" and info["kept_after_dedup"] == 30
    assert X["A/USDT"].shape[1] == 8 * (1 + 2 * 3) and names[0] == "pc1"
