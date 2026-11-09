"""043 LeakOracle: noise determinism, skill in expectation, config validation, and mixin safety.

No freqtrade: the mixin is exercised on a stub base whose populate_entry_trend sets enter_long from a
fixture and whose dp.runmode.value is settable.
"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from utils import LeakOracle as LO


def _dates(n, start="2024-01-01"):
    return pd.Series(pd.date_range(start, periods=n, freq="15min", tz="UTC"))


def _ba(true, pred):
    true, pred = np.asarray(true, bool), np.asarray(pred, bool)
    tpr = (pred & true).sum() / true.sum()
    tnr = (~pred & ~true).sum() / (~true).sum()
    return (tpr + tnr) / 2


# ---------------------------------------------------------------- (a) determinism

def test_bar_noise_is_a_pure_function_of_seed_pair_date():
    d = _dates(1000)
    u = LO.bar_uniform(3, "BTC/USDT", d)
    assert np.array_equal(u, LO.bar_uniform(3, "BTC/USDT", d))
    # slicing and reordering do not change a bar's draw
    assert np.array_equal(u[200:300], LO.bar_uniform(3, "BTC/USDT", d.iloc[200:300]))
    perm = np.random.default_rng(0).permutation(len(d))
    assert np.array_equal(u[perm], LO.bar_uniform(3, "BTC/USDT", d.iloc[perm]))
    # seeds, pairs and streams differ
    assert not np.array_equal(u, LO.bar_uniform(4, "BTC/USDT", d))
    assert not np.array_equal(u, LO.bar_uniform(3, "ETH/USDT", d))
    assert not np.array_equal(u, LO.bar_uniform(3, "BTC/USDT", d, stream=1))
    assert u.min() >= 0 and u.max() < 1


def test_date_unit_does_not_matter():
    d = _dates(50)
    ms = d.astype("datetime64[ms, UTC]")
    assert np.array_equal(LO.bar_uniform(1, "X/USDT", d), LO.bar_uniform(1, "X/USDT", ms))


def test_bar_normal_moments():
    z = LO.bar_normal(1, "BTC/USDT", _dates(200_000))
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1) < 0.01
    assert np.isfinite(z).all()


# ---------------------------------------------------------------- (b) (c) (d) skill

def _synthetic(n=200_000, pos=0.3, seed=0):
    rng = np.random.default_rng(seed)
    bit = rng.random(n) < pos
    r = np.where(bit, rng.exponential(0.01, n), -rng.exponential(0.01, n))
    sigma = np.full(n, 0.01)
    d = _dates(n)
    return r, sigma, LO.bar_uniform(5, "A/USDT", d), LO.bar_normal(5, "A/USDT", d), bit


@pytest.mark.parametrize("p", [0.5, 0.3, 0.1])
def test_flip_ba_is_one_minus_p_whatever_the_balance(p):
    r, s, u, z, bit = _synthetic()
    out = LO.oracle_bits(r, s, {"mode": "flip", "p": p, "seed": 5}, u, z)
    assert abs(_ba(bit, out) - (1 - p)) < 0.01


def test_magnitude_k0_is_perfect_and_ba_falls_with_k():
    r, s, u, z, bit = _synthetic()
    perfect = LO.oracle_bits(r, s, {"mode": "perfect"}, u, z)
    assert np.array_equal(perfect, bit.astype(np.int8))
    assert np.array_equal(LO.oracle_bits(r, s, {"mode": "magnitude", "k": 0.0, "seed": 5}, u, z), perfect)
    bas = [_ba(bit, LO.oracle_bits(r, s, {"mode": "magnitude", "k": k, "seed": 5}, u, z))
           for k in (0.25, 0.5, 1.0, 2.0, 4.0)]
    assert all(a > b for a, b in zip(bas, bas[1:]))


def test_magnitude_errors_concentrate_on_small_moves():
    r, s, u, z, bit = _synthetic()
    out = LO.oracle_bits(r, s, {"mode": "magnitude", "k": 1.0, "seed": 5}, u, z).astype(bool)
    wrong = out != bit
    small = np.abs(r) < np.quantile(np.abs(r), 1 / 3)
    assert wrong[small].mean() > 2 * wrong[~small].mean()


def test_nan_r_or_sigma_is_never_confirmed():
    r = np.array([0.01, np.nan, 0.02, 0.0])
    s = np.array([0.01, 0.01, np.nan, 0.01])
    u, z = np.zeros(4), np.zeros(4)
    assert LO.oracle_bits(r, s, {"mode": "perfect"}, u, z).tolist() == [1, 0, 1, 0]
    assert LO.oracle_bits(r, s, {"mode": "magnitude", "k": 1.0, "seed": 0}, u, z).tolist() == [1, 0, 0, 0]
    # flip: p=0.5 with u=0 flips everything, but a NaN r stays ineligible
    assert LO.oracle_bits(r, s, {"mode": "flip", "p": 0.5, "seed": 0}, u, z).tolist() == [0, 0, 0, 1]


def test_trailing_sigma_is_causal_and_warm_within_startup():
    close = pd.Series(np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 500))))
    full = LO.trailing_sigma(close, 26)
    cut = LO.trailing_sigma(close.iloc[:300], 26)
    pd.testing.assert_series_equal(full.iloc[:300], cut)
    assert full.iloc[48:].notna().all() and full.iloc[:48].isna().all()
    # the same bar gets the same sigma whatever the frame start, once 48 candles are inside it
    late = LO.trailing_sigma(close.iloc[100:], 26)
    np.testing.assert_allclose(late.iloc[48:].to_numpy(), full.iloc[148:].to_numpy())


# ---------------------------------------------------------------- (e) (f) registry and config

def test_register_is_idempotent_and_rejects_a_different_function():
    def f(s, df):
        return df["close"]
    LO.register_leaked_signal("_t_reg", f, 3)
    LO.register_leaked_signal("_t_reg", f, 3)
    with pytest.raises(LO.LeakOracleRefused):
        LO.register_leaked_signal("_t_reg", lambda s, df: df["close"], 3)
    assert LO.leaked_signal("_t_reg").horizon == 3
    with pytest.raises(LO.LeakOracleRefused):
        LO.leaked_signal("_t_missing")


@pytest.mark.parametrize("cfg", [
    {"mode": "nope"},
    {"mode": "flip", "p": 0.6, "seed": 1},
    {"mode": "flip", "p": -0.1, "seed": 1},
    {"mode": "flip", "p": 0.2},
    {"mode": "magnitude", "k": -1.0, "seed": 1},
    {"mode": "replay"},
])
def test_bad_config_raises(cfg):
    with pytest.raises(LO.LeakOracleRefused):
        LO.validate_config(cfg)


# ---------------------------------------------------------------- mixin on a stub

N = 300


class _StubBase:
    entry_chikou_period = SimpleNamespace(value=5)

    def __init__(self, config, runmode="backtest", enter=None):
        self.config = config
        self.dp = SimpleNamespace(runmode=SimpleNamespace(value=runmode))
        self._enter = enter
        self.started = False

    def bot_start(self, **kw):
        self.started = True

    def populate_entry_trend(self, df, md):
        df["enter_long"] = np.nan
        df.loc[self._enter, "enter_long"] = 1
        return df


def _value(strategy, df):
    n = int(strategy.entry_chikou_period.value)
    return df["close"].shift(-n) / df["close"] - 1


LO.register_leaked_signal("_t_stub", _value, "entry_chikou_period")


def _make(cfg, tmp_path, runmode="backtest", seed=0):
    rng = np.random.default_rng(seed)
    close = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, N))) * 100)
    df = pd.DataFrame({"date": _dates(N), "close": close})
    enter = pd.Series(rng.random(N) < 0.4)

    class Strat(LO.LeakOracleMixin, _StubBase):
        LEAK_SIGNAL = "_t_stub"
        LEAK_ORACLE = cfg
        LEAK_SINK_DIR = tmp_path

    return Strat({"runmode": SimpleNamespace(value=runmode)}, runmode=runmode, enter=enter), df, enter


def test_off_returns_the_same_object_and_writes_nothing(tmp_path):
    s, df, _ = _make({"mode": "off"}, tmp_path, runmode="dry_run")
    s.bot_start()
    out = s.populate_entry_trend(df, {"pair": "A/USDT"})
    assert out is df and list(out.columns) == ["date", "close", "enter_long"]
    assert not any(tmp_path.iterdir())


def test_perfect_enters_only_candidates_whose_future_is_higher(tmp_path):
    s, df, enter = _make({"mode": "perfect"}, tmp_path)
    s.bot_start()
    r = _value(s, df)
    out = s.populate_entry_trend(df, {"pair": "A/USDT"})
    entered = out["enter_long"] == 1
    assert (entered == (enter & (r > 0))).all()
    assert not entered.iloc[-5:].any()  # the last N bars have no future


@pytest.mark.parametrize("mode", ["dry_run", "live", "plot", "webserver"])
def test_non_off_refuses_at_construction_outside_backtest(tmp_path, mode):
    # construction is the refusal that matters: freqtrade swallows bot_start exceptions
    with pytest.raises(LO.LeakOracleRefused, match=mode):
        _make({"mode": "perfect"}, tmp_path, runmode=mode)


@pytest.mark.parametrize("mode", ["dry_run", "live"])
def test_later_hooks_refuse_too_if_the_run_mode_changes(tmp_path, mode):
    s, df, _ = _make({"mode": "perfect"}, tmp_path, runmode="backtest")
    s.dp.runmode.value = mode
    with pytest.raises(LO.LeakOracleRefused, match=mode):
        s.populate_entry_trend(df, {"pair": "A/USDT"})


def test_construction_with_real_runmode_enum(tmp_path):
    from freqtrade.enums import RunMode
    class Strat(LO.LeakOracleMixin, _StubBase):
        LEAK_SIGNAL = "_t_stub"
        LEAK_ORACLE = {"mode": "perfect"}
        LEAK_SINK_DIR = tmp_path
    Strat({"runmode": RunMode.BACKTEST})
    with pytest.raises(LO.LeakOracleRefused):
        Strat({"runmode": RunMode.DRY_RUN})
    with pytest.raises(LO.LeakOracleRefused):
        Strat({})  # no run mode at all is not an allowed one


def test_sink_rows_are_the_candidates(tmp_path):
    s, df, enter = _make({"mode": "flip", "p": 0.3, "seed": 2}, tmp_path)
    out = s.populate_entry_trend(df, {"pair": "A/USDT"})
    files = list((tmp_path / "Strat").glob("*.feather"))
    assert len(files) == 1 and files[0].name.startswith("A_USDT__")
    sink = pd.read_feather(files[0])
    assert len(sink) == int(enter.sum())
    assert (sink["entered"].to_numpy() == (out.loc[enter, "enter_long"] == 1).to_numpy()).all()
    meta = json.loads(files[0].with_suffix(".json").read_text())
    assert meta["mode"] == "flip" and meta["n_candidates"] == int(enter.sum()) and meta["horizon"] == 5


def test_same_seed_same_entries_different_seed_different(tmp_path):
    a, df, _ = _make({"mode": "flip", "p": 0.3, "seed": 2}, tmp_path / "a")
    b, df2, _ = _make({"mode": "flip", "p": 0.3, "seed": 2}, tmp_path / "b")
    c, df3, _ = _make({"mode": "flip", "p": 0.3, "seed": 9}, tmp_path / "c")
    ea = a.populate_entry_trend(df, {"pair": "A/USDT"})["enter_long"].fillna(0)
    eb = b.populate_entry_trend(df2, {"pair": "A/USDT"})["enter_long"].fillna(0)
    ec = c.populate_entry_trend(df3, {"pair": "A/USDT"})["enter_long"].fillna(0)
    assert ea.equals(eb) and not ea.equals(ec)


def test_replay_enters_only_file_bits_and_never_missing(tmp_path):
    s0, df, enter = _make({"mode": "off"}, tmp_path)
    cand = df.loc[enter, ["date"]].copy()
    cand["pair"] = "A/USDT"
    cand["bit"] = (np.arange(len(cand)) % 2).astype(np.int8)
    cand = cand.iloc[: len(cand) // 2]  # the rest is missing from the file
    f = tmp_path / "replay.feather"
    cand.reset_index(drop=True).to_feather(f)
    s, df, enter = _make({"mode": "replay", "file": str(f)}, tmp_path)
    out = s.populate_entry_trend(df, {"pair": "A/USDT"})
    entered_dates = set(out.loc[out["enter_long"] == 1, "date"])
    assert entered_dates == set(cand.loc[cand["bit"] == 1, "date"])
    meta = json.loads(next((tmp_path / "Strat").glob("*.json")).read_text())
    assert meta["n_replay_missing"] == int(enter.sum()) - len(cand)


# ---------------------------------------------------------------- 044 additions: sigma_fn, census, model keys

def test_sigma_fn_is_stored_default_none_and_part_of_identity():
    def f(s, df):
        return df["close"]

    def one(s, df):
        return np.ones(len(df))

    LO.register_leaked_signal("_t_sig", f, 3, sigma_fn=one)
    LO.register_leaked_signal("_t_sig", f, 3, sigma_fn=one)
    assert LO.leaked_signal("_t_sig").sigma_fn is one
    assert LO.leaked_signal("_t_stub").sigma_fn is None
    with pytest.raises(LO.LeakOracleRefused):
        LO.register_leaked_signal("_t_sig", f, 3, sigma_fn=None)


def test_census_mode_validates_and_its_bit_is_the_true_bit():
    assert LO.validate_config({"mode": "census"})["mode"] == "census"
    r = np.array([0.1, -0.2, np.nan, 0.0, 0.3])
    assert list(LO.oracle_bits(r, None, {"mode": "census"}, None, None)) == [1, 0, 0, 0, 1]


def test_census_blocks_nothing_and_sinks_every_candidate(tmp_path):
    s, df, enter = _make({"mode": "census"}, tmp_path)
    s.bot_start()
    r = _value(s, df)
    out = s.populate_entry_trend(df.copy(), {"pair": "A/USDT"})
    assert ((out["enter_long"] == 1) == enter).all()
    sink = pd.read_feather(next(tmp_path.rglob("*.feather")))
    assert len(sink) == int(enter.sum())
    assert (sink["oracle_bit"] == sink["bit"]).all()
    assert (sink["entered"] == 1).all()
    np.testing.assert_allclose(sink["r"].to_numpy(), r[enter.to_numpy()].to_numpy())


def test_census_refuses_outside_backtest(tmp_path):
    with pytest.raises(LO.LeakOracleRefused):
        _make({"mode": "census"}, tmp_path, runmode="dry_run")


def _value_sig(strategy, df):
    return _value(strategy, df)


LO.register_leaked_signal("_t_stub_sig", _value_sig, "entry_chikou_period",
                          sigma_fn=lambda s, df: np.full(len(df), 7.0))


def test_registered_sigma_fn_reaches_the_sink(tmp_path):
    s, df, enter = _make({"mode": "magnitude", "k": 0.5, "seed": 1}, tmp_path)
    type(s).LEAK_SIGNAL = "_t_stub_sig"
    s.populate_entry_trend(df.copy(), {"pair": "A/USDT"})
    sink = pd.read_feather(next(tmp_path.rglob("*.feather")))
    assert (sink["sigma"] == 7.0).all()


def test_mixin_attributes_never_rekey_a_model():
    assert {"LEAK_SIGNAL", "LEAK_ORACLE", "LEAK_SINK_DIR"} <= set(LO.LeakOracleMixin.MODEL_KEY_IGNORED)
