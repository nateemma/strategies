"""NNNC_LongShort_Calm: the volatility line, no use of later data, only short entries are touched.

    PYTHONPATH=.:NNNC:utils:LongShort ../../.venv/bin/python -m pytest LongShort/tests -q
"""
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

import NNNC_LongShort_Calm as M
from Framework import ModelKey as MK

A, B, C = (f"{x}/USDT:USDT" for x in "ABC")


def daily(n=500, seed=0):
    rng, t = np.random.default_rng(seed), pd.date_range("2024-01-01", periods=n, tz="UTC").as_unit("ns")
    return pd.DataFrame({p: 100 * np.exp(np.cumsum(rng.normal(0, s, n))) for p, s in ((B, .01), (C, .06))}, t)


def test_the_volatile_coin_is_skipped_and_later_data_changes_nothing():
    c = daily()
    f = M.calm_days(c, .2)
    assert not f.iloc[:30].any().any()                    # no line in the first month: nothing lies before it
    late = f[f.index >= "2024-06-01"]
    assert late[B].all() and .4 < late[C].mean() < .8     # the top fifth of both coins together is about two fifths of the wild one
    for d in ("2024-08-01", "2024-09-17", "2025-03-31"):
        t = pd.Timestamp(d, tz="UTC")
        assert M.calm_days(c[c.index < t], .2).loc[t].equals(f.loc[t])


def bot(mode, history):
    s = M.NNNC_LongShort_Calm.__new__(M.NNNC_LongShort_Calm)
    s.config, s.dp = {"longshort": {"long_pairs": [A], "short_pairs": [B, C]}}, NS(runmode=NS(value=mode))
    s.history = history
    return s


def test_only_short_entries_are_removed(monkeypatch):
    c = daily()
    monkeypatch.setattr(M.NNNC_LongShort, "populate_entry_trend", lambda self, d, m: d.assign(enter_short=1, enter_long=1))
    s = bot("backtest", lambda p, tf, n: c[[p]].set_axis(["close"], axis=1))
    d = pd.DataFrame({"date": pd.date_range("2024-07-01", "2024-08-01", freq="15min", tz="UTC")})
    f = M.calm_days(c, .2)
    x = s.populate_entry_trend(d.copy(), {"pair": C})
    day = (x.date + pd.Timedelta("15min")).dt.floor("1D")          # the 23:45 candle closes on, and trades in, the next day
    assert (x.enter_short.to_numpy(bool) == f[C].reindex(day).to_numpy()).all() and 0 < x.enter_short.mean() < 1
    assert (x.enter_long == 1).all()
    assert (s.populate_entry_trend(d.copy(), {"pair": A}).enter_short == 1).all()


def test_a_failed_download_means_no_new_shorts_in_a_running_bot_only():
    def fail(*a):
        raise OSError("no connection")

    t = pd.Series(pd.date_range("2024-07-01", periods=5, freq="15min", tz="UTC"))
    assert not bot("dry_run", fail)._calm(B, t).any()
    with pytest.raises(OSError):
        bot("backtest", fail)._calm(B, t)


def test_the_model_is_shared_with_the_plain_strategy():
    assert {"SHORT_SKIP"} <= set(MK.merged(M.NNNC_LongShort_Calm, "MODEL_KEY_IGNORED"))
    assert {"populate_entry_trend", "_calm"} <= set(MK.merged(M.NNNC_LongShort_Calm, "MODEL_KEY_METHODS_IGNORED"))
