"""059 T004: future-path statistics read only future bars; a past-reading statistic is refused; gaps are unknown."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.fld import future as F


def _frame(seed: int, n: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    o = np.r_[c[0], c[:-1]]
    hi = np.maximum(o, c) * (1 + rng.uniform(0, 0.002, n))
    lo = np.minimum(o, c) * (1 - rng.uniform(0, 0.002, n))
    d = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"date": d, "open": o, "high": hi, "low": lo, "close": c, "volume": rng.uniform(1, 2, n)})


def _frames(n_pairs: int = 7) -> dict[str, pd.DataFrame]:
    return {f"P{i}/USDT": _frame(i) for i in range(n_pairs)}


def test_every_statistic_passes_the_perturbation_check():
    res = F.leak_check(_frames(), "P0/USDT")
    failed = {k: v for k, v in res.items() if not v["pass"]}
    assert not failed, failed
    # liveness: every statistic actually changes somewhere inside its allowed window
    assert all(v["changed"] > 0 for v in res.values()), [k for k, v in res.items() if v["changed"] == 0]


def test_a_past_reading_statistic_is_refused(monkeypatch):
    orig_pp, orig_cols = F.per_pair, F.columns

    def per_pair(df):
        t = orig_pp(df)
        t["bad_1"] = np.r_[np.nan, df["close"].to_numpy(float)[:-1]] / df["close"].to_numpy(float)
        return t

    monkeypatch.setattr(F, "per_pair", per_pair)
    monkeypatch.setattr(F, "columns", lambda: {**orig_cols(), "bad_1": {"kind": "bad", "h": 1, "sigma": False}})
    res = F.leak_check(_frames(), "P0/USDT")
    assert res["bad_1"]["pass"] is False
    assert res["ret_8"]["pass"] is True


def test_a_window_containing_a_gap_bar_is_unknown():
    f = _frame(3)
    k = 1000
    for col in ("open", "high", "low"):
        f.loc[k, col] = f.loc[k, "close"]
    f.loc[k, "volume"] = 0.0                       # a filled candle
    t = F.per_pair(f)
    assert np.isnan(t.loc[k - 1, "ret_1"]) and np.isnan(t.loc[k - 8, "ret_8"])
    assert np.isnan(t.loc[k, "ret_1"])             # reference bar is a gap
    assert np.isfinite(t.loc[k - 9, "ret_8"]) and np.isfinite(t.loc[k + 1, "ret_8"])
    assert np.isnan(t.loc[k - 48, "rv_48"]) and np.isfinite(t.loc[k - 49, "rv_48"])


def test_values_match_hand_computation():
    f = _frame(5, 600)
    t = F.per_pair(f)
    c, hi, lo, o = (f[k].to_numpy(float) for k in ("close", "high", "low", "open"))
    i, h = 100, 16
    assert np.isclose(t.loc[i, f"ret_{h}"], np.log(c[i + h] / c[i]))
    assert np.isclose(t.loc[i, f"tr_{h}"], np.log(c[i + h] / o[i + 1]))
    assert np.isclose(t.loc[i, f"mfe_{h}"], np.log(c[i + 1: i + h + 1].max() / c[i]))
    assert np.isclose(t.loc[i, f"mae_{h}"], -np.log(c[i + 1: i + h + 1].min() / c[i]))
    assert np.isclose(t.loc[i, f"rng_{h}"], np.log(hi[i + 1: i + h + 1].max() / lo[i + 1: i + h + 1].min()))
    assert np.isnan(t.loc[len(f) - 3, "ret_8"])    # fewer than h future bars


def test_cross_sectional_needs_enough_pairs():
    few = F.cross_sectional({p: F.per_pair(x) for p, x in _frames(4).items()})
    assert few["P0/USDT"]["xs_rank_8"].isna().all()
    ok = F.cross_sectional({p: F.per_pair(x) for p, x in _frames(7).items()})
    v = ok["P0/USDT"]["xs_rank_8"].dropna()
    assert len(v) > 4000 and v.between(0, 1).all()
