"""The rate cap on NNNC and the GARCH features (nnnc_first_uses.json)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.rules_sandbox import garch as G
from research.rules_sandbox import rules as RU

STRAT = Path(RU.__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT / "NNNC")]


def _ctx(n=3000):
    rng = np.random.default_rng(1)
    dates = pd.date_range("2023-01-01", periods=n, freq="15min", tz="UTC")
    t = pd.DataFrame({"pair": "A/USDT", "date": dates, "volume": 1.0})
    s = rng.random(n)
    book = {"book": "t", "source": "ARO", "entry_score": "p_buy", "sizer": {"share": 0.5, "weights": [1.0, 0.5]},
            "folds": {"f00": {"train_timerange": "20210101-20230101", "threshold": 0.5}}}
    sd = pd.date_range(end=dates[0] - pd.Timedelta("15min"), periods=64, freq="15min", tz="UTC")
    st = pd.DataFrame({"pair": "A/USDT", "date": sd, "score": rng.random(64)})
    w = np.where(s > 0.5, 1.0, 0.5) / 0.75
    return RU.Context(book, "f00", 1, t, np.ones(n, dtype=bool), w, s, st, {}, None)


def test_rate_keys_follow_the_book(monkeypatch, tmp_path):
    f = tmp_path / "r.json"
    f.write_text('{"rates_aro": {"x": {"rate": 0.1}}, "rates_aro_s2": {"x": {"rate": 0.2}}, "rates_cs_aro": {"x": {"rate": 0.3}}, "rates": {"x": {"rate": 0.4}}}')
    monkeypatch.setattr(RU, "RATES", f)
    c = _ctx()
    c.book["folds"]["f00"]["train_timerange"] = "x"
    assert RU._rate(c, None, None, 1.0) == 0.3  # sizer book
    c.book = {**c.book, "sizer": None}
    assert RU._rate(c, None, None, 1.0) == 0.1
    c.seed = 2
    assert RU._rate(c, None, None, 1.0) == 0.2
    c.seed, c.book = 1, {**c.book, "source": "MT2B"}
    assert RU._rate(c, None, None, 1.0) == 0.4


def test_agree_cap_keeps_entries_and_only_lowers_agreeing_stakes():
    c = _ctx()
    e = RU.get("rate_cap_agree", rate=0.1).run(c)
    assert np.array_equal(e.mask, c.mask)
    changed = ~np.isclose(e.weights, c.weights)
    assert changed.any()
    assert (c.score[changed] > 0.5).all()  # only rows that agreed
    assert np.allclose(e.weights[changed], 0.5 / 0.75)  # now weighted as a disagree
    assert np.allclose(e.weights[c.score <= 0.5], c.weights[c.score <= 0.5])


def test_agree_cap_is_past_only():
    RU.check_lookahead(RU.get("rate_cap_agree", rate=0.1), _ctx())


def test_agree_cap_scales_a_tr_weight_rather_than_replacing_it():
    c = _ctx()
    base = RU.get("rate_cap_agree", rate=0.1).run(c).weights
    c2 = _ctx()
    c2.weights = c2.weights * (4.0 / 3.0)
    assert np.allclose(RU.get("rate_cap_agree", rate=0.1).run(c2).weights, base * 4.0 / 3.0)


def test_agree_cap_refused_without_a_sizer():
    c = _ctx()
    c.book = {**c.book, "sizer": None}
    with pytest.raises(RU.RuleRefused):
        RU.get("rate_cap_agree", rate=0.1).run(c)


def test_nnnc_mixin_matches_the_sandbox_rule():
    from _rate_cap import rolling_cap

    p = np.random.default_rng(2).random(4000)
    assert np.allclose(rolling_cap(p, 0.05, RU.RC_WINDOW, RU.RC_MIN_PERIODS), RU.rolling_cap(p, 0.05), equal_nan=True)


def _series(n=6000, seed=3):
    """A GJR process with a known time-of-day pattern."""
    rng = np.random.default_rng(seed)
    dates = np.datetime64("2021-01-01T00:00") + np.arange(n) * np.timedelta64(15, "m")
    pat = 1.0 + 0.5 * np.sin(2 * np.pi * G.slots(dates) / 96)
    h, x = 1.0, np.zeros(n)
    for t in range(n):
        x[t] = np.sqrt(h) * rng.standard_t(6) / np.sqrt(1.5)
        h = 0.05 + 0.05 * x[t] ** 2 + 0.1 * x[t] ** 2 * (x[t] < 0) + 0.85 * h
    r = 1e-3 * pat * x
    return 100.0 * np.exp(np.cumsum(r)), np.ones(n), dates


def test_returns_skip_bars_without_volume_and_gaps():
    dates = np.datetime64("2021-01-01T00:00") + np.arange(6) * np.timedelta64(15, "m")
    dates[3:] += np.timedelta64(2, "D")
    c = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    keep, r = G.returns(c, np.array([1, 0, 1, 1, 1, 1.0]), dates)
    assert list(keep) == [0, 2, 3, 4, 5]
    assert np.isclose(r[1], np.log(4.0))  # from the last bar with volume
    assert r[2] == 0.0  # across the gap
    assert np.isclose(r[3], np.log(2.0))


def test_variance_recursion_is_the_gjr_definition():
    x = np.array([1.0, -2.0, 0.5])
    h = G.variance(x, 0.1, 0.05, 0.1, 0.8, 1.0)
    assert np.isclose(h[1], 0.1 + 0.05 * 1.0 + 0.8 * 1.0)
    assert np.isclose(h[2], 0.1 + 0.05 * 4.0 + 0.1 * 4.0 + 0.8 * h[1])
    assert len(h) == 4


def test_seasonal_scale_reads_only_the_bars_passed():
    r = np.r_[np.ones(96), 100 * np.ones(96)]
    sl = np.r_[np.arange(96), np.arange(96)]
    assert np.allclose(G.seasonal_scale(r[:96], sl[:96]), 1.0)


def test_features_reproduce_the_fit_and_do_not_read_later_bars():
    pytest.importorskip("arch")
    c, v, d = _series()
    cut = d[4000]
    df, info = G.features(c, v, d, cut)  # raises if the filter differs from the fit's conditional volatility
    assert info["train_bars"] == 4000 and info["gjr"]["gamma"] > 0
    c2 = c.copy()
    c2[5000:] *= 3.0  # later bars change: parameters come from before the cutoff, so nothing earlier moves
    df2, info2 = G.features(c2, v, d, cut)
    assert info2["gjr"] == info["gjr"]
    a, b = df.iloc[:5000], df2.iloc[:5000]
    assert np.allclose(a[["shock", "vol_ratio", "asym"]], b[["shock", "vol_ratio", "asym"]], equal_nan=True)


def test_shock_uses_the_forecast_made_before_the_bar():
    c, v, d = _series(800)
    keep, r = G.returns(c, v, d)
    x = r / np.std(r)
    h = G.variance(x, 0.05, 0.05, 0.1, 0.85, 1.0)
    x2 = x.copy()
    x2[500] = 50.0
    h2 = G.variance(x2, 0.05, 0.05, 0.1, 0.85, 1.0)
    assert h2[500] == h[500] and h2[501] != h[501]


@pytest.mark.parametrize("feature,tail", [("shock", "low"), ("shock", "high"), ("persistence", "high")])
def test_garch_gate_vetoes_its_tail_and_keeps_a_bar_without_a_feature(monkeypatch, feature, tail):
    dates = pd.date_range("2023-01-01", periods=4, freq="15min", tz="UTC")
    t = pd.DataFrame({"pair": ["A/USDT"] * 2 + ["B/USDT"] * 2, "date": list(dates[:2]) + list(dates[:2])})
    g = pd.DataFrame({"pair": ["A/USDT", "B/USDT", "B/USDT"], "date": [dates[0], dates[0], dates[1]], "shock": [-5.0, 5.0, 0.0]})
    fits = {"c": {"A/USDT": {"persistence": 0.99, "cuts": {"shock": {"0.2": -1.0, "0.8": 1.0}}},
                  "B/USDT": {"persistence": 0.90, "cuts": {"shock": {"0.2": -1.0, "0.8": 1.0}}}}}
    monkeypatch.setattr(G, "load", lambda c: g)
    monkeypatch.setattr(G, "fits", lambda: fits)
    book = {"book": "t", "folds": {"f00": {"train_timerange": "a-c"}}}
    c = RU.Context(book, "f00", 1, t, np.ones(4, dtype=bool), np.ones(4), None)
    e = RU.get("garch_gate", feature=feature, tail=tail).run(c)
    want = {("shock", "low"): [True, False, False, False], ("shock", "high"): [False, False, True, False],
            ("persistence", "high"): [True, True, False, False]}[(feature, tail)]
    assert list(~e.mask) == want


def test_garch_gate_book_cuts_use_the_tail_cut(monkeypatch):
    dates = pd.date_range("2023-01-01", periods=2, freq="15min", tz="UTC")
    t = pd.DataFrame({"pair": "A/USDT", "date": dates})
    g = pd.DataFrame({"pair": "A/USDT", "date": dates, "vol_ratio": [1.0, 3.0]})
    fits = {"c": {"A/USDT": {"cuts": {"vol_ratio": {"0.8": 0.1}}}}}  # the pair's cut would veto both
    monkeypatch.setattr(G, "load", lambda c: g)
    monkeypatch.setattr(G, "fits", lambda: fits)
    monkeypatch.setattr(G, "tail_cut", lambda c, f, lv: 2.0)
    c = RU.Context({"book": "t", "folds": {"f00": {"train_timerange": "a-c"}}}, "f00", 1, t, np.ones(2, dtype=bool), np.ones(2), None)
    assert list(RU.get("garch_gate", feature="vol_ratio", tail="high", cuts="book").run(c).mask) == [True, False]


def _info(c, v, d, cut):
    _, info = G.features(c, v, d, cut)
    return info


def test_forecast_frame_does_not_read_later_bars_and_calibrates_on_training():
    pytest.importorskip("arch")
    c, v, d = _series()
    atr = np.full(len(c), 0.005) + 1e-3 * np.sin(np.arange(len(c)) / 50.0)
    cut, end = d[4000], d[-1]
    info = _info(c, v, d, cut)
    a = G.forecast_frame(c, v, d, atr, cut, info, end)
    c2 = c.copy()
    c2[5000:] *= 3.0
    b = G.forecast_frame(c2, v, d, atr, cut, info, end)
    cols = [x for x in a.columns if x.startswith(("garch_", "atr_", "rolling_", "sig_")) or x == "atr_eq"]
    assert np.allclose(a.loc[:4999, cols], b.loc[:4999, cols], equal_nan=True)  # forecasts stand on the past
    tr = a.iloc[:3904]  # targets ending before the cutoff
    for m in ("garch", "atr", "rolling"):  # same mean as what happened on training rows
        ok = tr[f"y_96"].notna() & tr[f"{m}_96"].notna()
        assert np.isclose(tr.loc[ok, f"{m}_96"].mean(), tr.loc[ok, "y_96"].mean(), rtol=1e-6)


def test_forecast_target_is_the_next_bars_only_and_stops_at_the_end():
    pytest.importorskip("arch")
    c, v, d = _series(5000)
    info = _info(c, v, d, d[4000])
    f = G.forecast_frame(c, v, d, np.full(len(c), 0.005), d[4000], info, d[4500])
    _, r = G.returns(c, v, d)
    assert np.isclose(f.loc[100, "y_4"], (r[101:105] ** 2).sum())
    assert f["y_4"].iloc[4497:].isna().all() and f["y_4"].iloc[:4496].notna().all()


def test_vol_sizer_lowers_stakes_when_the_forecast_is_high(monkeypatch):
    t = pd.DataFrame({"pair": "A/USDT", "date": pd.date_range("2023-01-01", periods=3, freq="15min", tz="UTC"), "atr_pct_roll": [0.01, 0.02, np.nan]})
    monkeypatch.setattr(G, "sizer_ref", lambda c, s: {"median": 0.01, "norm": 1.0})
    c = RU.Context({"book": "t", "folds": {"f00": {"train_timerange": "a-c"}}}, "f00", 1, t, np.ones(3, dtype=bool), np.full(3, 2.0), None)
    assert list(RU.get("vol_sizer", source="atr").run(c).weights) == [2.0, 1.0, 2.0]


def test_garch_exit_replaces_atr_and_applied_rule_reaches_the_table(monkeypatch):
    from research.rules_sandbox import books as B

    dates = pd.date_range("2023-01-01", periods=2, freq="15min", tz="UTC")
    t = pd.DataFrame({"pair": "A/USDT", "date": dates, "atr_pct_roll": [0.01, 0.02]})
    monkeypatch.setattr(G, "load_forecast", lambda c: pd.DataFrame({"pair": ["A/USDT"], "date": [dates[0]], "atr_eq": [0.05]}))
    c = RU.Context({"book": "t", "folds": {"f00": {"train_timerange": "a-c"}}}, "f00", 1, t, np.ones(2, dtype=bool), np.ones(2), None)
    out, over = B.apply_rules(c, [{"name": "garch_exit", "params": {"k": 2.0}}])
    assert list(out.table["atr_pct_roll"]) == [0.05, 0.02] and over == {"take_profit_atr_mult": 2.0}


def _ar_closes(phi, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    p = np.zeros(n)
    for t in range(1, n):
        p[t] = phi * p[t - 1] + 0.002 * rng.standard_normal()
    dates = np.datetime64("2024-01-01") + np.arange(n) * np.timedelta64(15, "m")
    return np.exp(p + 3.0), np.ones(n), dates


def test_price_pole_recovers_known_poles():
    from research.rules_sandbox import garch_pole as GP

    for phi in (0.9, 0.99):
        f = GP.price_pole(*_ar_closes(phi))
        assert abs(np.nanmedian(f["phi"]) - phi) < 0.01
    stable, walk = (np.nanmedian(GP.price_pole(*_ar_closes(p))["df"]) for p in (0.9, 1.0))
    assert stable < -2.86 < walk


def test_price_pole_reads_the_past_only():
    from research.rules_sandbox import garch_pole as GP

    c, v, d = _ar_closes(0.99)
    a = GP.price_pole(c, v, d)
    c2 = c.copy()
    c2[3500:] *= 1.5
    b = GP.price_pole(c2, v, d)
    assert np.allclose(a["phi"][:3500], b["phi"][:3500], equal_nan=True)
    assert np.isnan(a["phi"][:GP.MIN_BARS - 1]).all()  # a 30-day window is 2,880 bars here, but under 1,000 is refused


def test_price_pole_skips_bars_without_volume():
    from research.rules_sandbox import garch_pole as GP

    c, v, d = _ar_closes(0.99)
    v[::3] = 0.0
    assert len(GP.price_pole(c, v, d)) == int((v > 0).sum())


def test_price_pole_gate_vetoes_the_named_tail_only(monkeypatch):
    from research.rules_sandbox import garch_pole as GP

    c = _ctx(10)
    df = np.array([-5.0, -1.0, 0.0, 2.0, np.nan, -5.0, -1.0, 0.0, 2.0, 1.0])
    monkeypatch.setattr(GP, "load_price", lambda p: pd.DataFrame({"pair": p, "date": c.table["date"], "df": df}))
    monkeypatch.setattr(GP, "cut", lambda cutoff, level: {"0.2": -2.0, "0.8": 1.0}[level])
    hi = RU._price_pole_gate(c, "high").mask
    lo = RU._price_pole_gate(c, "low").mask
    assert list(np.flatnonzero(~hi)) == [3, 8]  # above 1.0; the bar with no pole stays
    assert list(np.flatnonzero(~lo)) == [0, 5]
    with pytest.raises(RU.RuleRefused):
        RU._price_pole_gate(c, "mid")


def test_guarded_factor_withholds_only_the_up_weight():
    from research.rules_sandbox import garch_pole as GP

    v = np.array([0.5, 1.0, 2.0, 4.0, 0.5, 2.0])
    on = np.array([False, False, False, False, True, True])
    assert list(GP.factor(v, 1.0, on)) == [0.5, 1.0, 1.5, 1.5, 0.5, 1.0]
    with pytest.raises(ValueError):
        GP.guard_on(pd.DataFrame({"pair": ["A"], "date": [pd.Timestamp("2024-01-01", tz="UTC")]}), "up")


def test_recovery_guard_is_breadth_released_while_the_share_falls(monkeypatch):
    from research.rules_sandbox import garch_pole as GP

    idx = pd.date_range("2024-01-01", periods=5 * 96 + 1, freq="15min", tz="UTC")
    share = pd.Series(np.nan, index=idx)
    share.iloc[96:] = 0.8  # 0.8 from day 1, 0.7 from day 3, 0.4 on the last bar
    share.iloc[3 * 96:] = 0.7
    share.iloc[-1] = 0.4
    monkeypatch.setattr(GP, "breadth", lambda: share)
    at = [idx[100], idx[2 * 96], idx[3 * 96], idx[4 * 96 - 1], idx[4 * 96 + 10], idx[-1]]
    t = pd.DataFrame({"pair": "A", "date": at})
    # day 1 + 4 bars: earlier share NaN -> breadth decides (on); day 2: 0.8 vs 0.8 (on); day 3: 0.7 < 0.8 (off);
    # day 4 - 1 bar: 0.7 vs 0.8 (off); day 4 + 10 bars: 0.7 vs 0.7 (on); last: 0.4, breadth itself off
    assert list(GP.guard_on(t, "recovery")) == [True, True, False, False, True, False]
    assert list(GP.guard_on(t, "breadth")) == [True, True, True, True, True, False]


def test_round_9_guards_release_only_on_a_lasting_or_btc_backed_recovery(monkeypatch):
    from research.rules_sandbox import garch_pole as GP

    idx = pd.date_range("2024-01-01", periods=6 * 96, freq="15min", tz="UTC")
    share = pd.Series(0.9, index=idx)
    share.iloc[3 * 96:] = 0.8  # day 3: below 24 h and 72 h earlier
    share.iloc[4 * 96:] = 0.85  # day 4: above 24 h earlier
    share.iloc[5 * 96:] = 0.7  # day 5: below both
    btc = pd.Series(-0.01, index=idx)
    btc.iloc[5 * 96:] = 0.02
    monkeypatch.setattr(GP, "breadth", lambda: share)
    monkeypatch.setattr(GP, "btc_trend", lambda: btc)
    t = pd.DataFrame({"pair": "A", "date": [idx[3 * 96 + 5], idx[4 * 96 + 5], idx[5 * 96 + 5]]})
    assert list(GP.guard_on(t, "recovery")) == [False, True, False]
    assert list(GP.guard_on(t, "recovery72")) == [False, True, False]
    assert list(GP.guard_on(t, "recovery_btc")) == [True, True, False]  # BTC below its EMA until day 5


def test_a_stake_only_change_counts_as_changed():
    from types import SimpleNamespace as T

    from research.nnnc_switches.judge import fold_changed
    from research.rules_sandbox import records as REC

    t = [T(pair="A", open_date=pd.Timestamp("2024-01-01", tz="UTC"), close_date=pd.Timestamp("2024-01-02", tz="UTC"), stake=900.0, profit_ratio=0.01)]
    u = [T(**{**vars(t[0]), "stake": 1200.0})]
    assert REC.trades_hash(t) == REC.trades_hash(u) and REC.stakes_hash(t) != REC.stakes_hash(u)
    a, c = {"trades_hash": "x", "stakes_hash": REC.stakes_hash(u)}, {"trades_hash": "x", "stakes_hash": REC.stakes_hash(t)}
    assert fold_changed(a, c)
    assert not fold_changed({"trades_hash": "x"}, {"trades_hash": "x"})  # a freqtrade record: as before
    assert not fold_changed({"trades_hash": "x", "stakes_hash": "s"}, {"trades_hash": "x"})
    assert fold_changed({"trades_hash": "x"}, {"trades_hash": "y"})


def test_round_10_derisk_halves_breadth_on_stakes_and_keeps_capital(monkeypatch):
    from research.rules_sandbox import garch_pole as GP

    ctx = _ctx(8)
    on = np.array([True, True, False, True, False, False, True, False])
    v = np.array([0.5, 2.0, 2.0, np.nan, 1.0, 0.5, 1.0, 1.0])
    monkeypatch.setattr(GP, "guard_on", lambda t, g: on if g == "breadth" else np.zeros(len(t), bool))
    monkeypatch.setattr(GP, "rolling_vol", lambda t: v)
    monkeypatch.setattr(GP, "rolling_ref", lambda c: {"median": 1.0, "norm_derisk0.5": 0.8, "norm_breadth_derisk0.5": 0.5})
    e = RU.get("breadth_derisk", d=0.5).run(ctx)
    assert np.allclose(e.weights / ctx.weights, np.where(on, 0.5, 1.0) / 0.8)
    e = RU.get("rolling_sizer", guard="breadth", derisk=0.5).run(ctx)
    # on: min(clip(v), 1) x 0.5; off: clip(v, 0.5, 1.5); both / 0.5; no measure (nan): 1
    assert np.allclose(e.weights / ctx.weights, [0.5, 1.0, 3.0, 1.0, 2.0, 1.0, 1.0, 2.0])
    with pytest.raises(RU.RuleRefused):
        RU.get("rolling_sizer", guard="down", derisk=0.5).run(ctx)
    # the norms are the factors' means on the entries
    n = GP.derisk_norms(np.array([0.5, 2.0, 1.0]), 1.0, np.array([True, False, True]))
    assert np.isclose(n["norm_derisk0.5"], 2 / 3) and np.isclose(n["norm_breadth_derisk0.5"], (0.25 + 1.5 + 0.5) / 3)


def test_round_11_rel96_is_own_minus_the_other_pairs_mean(monkeypatch):
    from research.rules_sandbox import garch_pole as GP

    idx = pd.date_range("2024-01-01", periods=3, freq="15min", tz="UTC")
    vals = {"A": [0.1, -0.2, 0.0], "B": [0.0, 0.0, np.nan], **{p: [0.04, 0.04, 0.04] for p in "CDEFG"}}
    wide = pd.DataFrame(vals, index=idx)
    monkeypatch.setattr(GP, "_ret96_wide", lambda: wide)
    t = pd.DataFrame({"pair": ["A", "A", "B", "Z"], "date": [idx[0], idx[1], idx[2], idx[0]]})
    r = GP.rel96(t)
    assert np.isclose(r[0], 0.1 - 0.2 / 6) and np.isclose(r[1], -0.2 - 0.2 / 6)
    assert np.isnan(r[2]) and np.isnan(r[3])  # no own value; not in the whitelist
    wide.iloc[0, 2:] = np.nan  # 2 pairs left: under BREADTH_MIN_PAIRS
    assert np.isnan(GP.rel96(t.iloc[:1])[0])


def test_round_11_factors_favour_the_named_side_and_leave_no_state_at_1():
    from research.rules_sandbox import trend as T

    s = np.array([0.01, -0.01, 0.0, np.nan])
    assert list(T.trend_factor(s, "with")) == [1.0, 0.5, 0.5, 1.0]
    assert list(T.trend_factor(s, "against")) == [0.5, 1.0, 1.0, 1.0]
    assert list(T.rel_factor(s, "idio")) == [0.5, 1.0, 0.5, 1.0]
    assert list(T.rel_factor(s, "sys")) == [1.0, 0.5, 1.0, 1.0]
    with pytest.raises(RU.RuleRefused):
        RU.get("trend_sizer", direction="up").run(_ctx(8))
