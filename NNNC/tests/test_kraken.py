"""NNNC_Kraken: the same decisions in a dry run as in a backtest on the same candles, start values, and the settings file.

    ../../.venv/bin/python -m pytest NNNC/tests/test_kraken.py -q
"""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

STRAT = Path(__file__).resolve().parents[2]

from NNNC_Kraken import NNNC_Kraken  # noqa: E402  (first: it puts LongShort/ on the path)

import _history  # noqa: E402
from _long_book import LongBookMixin  # noqa: E402

COINS = [f"{c}/USD" for c in "ABCDEFGHIJ"]
NOW = pd.Timestamp.now(tz="UTC").floor("15min")          # the entry bar; the signal bar is the one before


def candles(seed, fall=False, n=400):
    t = pd.date_range(end=NOW - pd.Timedelta("15min"), periods=n, freq="15min")
    r = np.random.default_rng(seed).normal(0, .002, n)
    if fall:
        r[-10:] -= .01
    c = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({"date": t, "open": c, "high": c, "low": c, "close": c, "volume": 1.0})


def daily(last_close):
    t = pd.date_range(end=NOW.floor("1D") - pd.Timedelta("1D"), periods=260, freq="1D")
    c = np.r_[np.full(259, 100.0), last_close]
    return pd.DataFrame({"date": t, "open": c, "high": c, "low": c, "close": c, "volume": 1.0})


class Below:
    """stands for the rest of the strategy: hands the stake through"""
    timeframe = "15m"

    def custom_stake_amount(self, pair, t, rate, stake, *a, **k):
        return stake


class Book(LongBookMixin, Below):
    BEAR_PAIR = NNNC_Kraken.BEAR_PAIR


def book(mode, fall, btc, monkeypatch):
    s = Book()
    d = {p: candles(i, fall) for i, p in enumerate(COINS)}
    ask = NS(get_historic_ohlcv=lambda pair, tf, since, kind: daily(btc) if (pair, tf) == ("BTC/USD", "1d") else pytest.fail(pair))
    s.config = {"candle_type_def": "spot", "datadir": Path("."), "stake_currency": "USD"}
    s.dp = NS(runmode=NS(value=mode), _exchange=ask, get_pair_dataframe=lambda p, tf: d[p], get_analyzed_dataframe=lambda p, tf: (d[p], None))
    s.training_whitelist = lambda: COINS
    s.learned = lambda: {"volatility": [i * 1e-5 for i in range(1500)]}
    monkeypatch.setattr(_history, "stored", lambda st, pair, tf: _history._frame(daily(btc)))
    return s


@pytest.mark.parametrize("fall", [False, True])
@pytest.mark.parametrize("btc", [150.0, 50.0])
def test_a_dry_run_decides_as_a_backtest(fall, btc, monkeypatch):
    r = {}
    for mode in ("backtest", "dry_run"):
        s = book(mode, fall, btc, monkeypatch)
        r[mode] = (s._crash_at(NOW - pd.Timedelta("15min")), s._bear_on(NOW),
                   [s.custom_stake_amount(p, NOW, 1.0, 900, 5, 9000, 1, "x", "long") for p in COINS])
    assert r["backtest"] == r["dry_run"]
    assert r["dry_run"][0] is fall and r["dry_run"][1] is (btc < 100)
    assert len(set(r["dry_run"][2])) > 5 and max(r["dry_run"][2]) <= 1800 * (.25 if btc < 100 else 1)


def test_defaults_are_the_best_kraken_settings():
    k = NNNC_Kraken
    assert (k.VOL_TILT, k.CRASH_HOLD, k.BEAR_SCALE, k.MK_ENTRY, k.MK_FALLBACK, k.MX_ON) == (True, True, .25, True, True, True)
    assert k.DATA_VENUE == "kraken" and k.LEARNED is None and k.MIN_BUY_GAIN_THRESHOLD == .03


def test_it_does_not_use_the_research_folders(monkeypatch, tmp_path):
    import _mk_exec
    import _mk_exit

    for m in (_mk_exec, _mk_exit):
        monkeypatch.setattr(m, "SIDECAR", tmp_path / "no")
    NNNC_Kraken._mk_log(None, {})
    NNNC_Kraken._mx_log(None, {})
    assert not (tmp_path / "no").exists()


def test_the_settings_file_fits_the_strategy():
    c = json.loads((STRAT / "config" / "config_kraken_book.json").read_text())
    assert c["dry_run"] and c["exchange"]["name"] == "kraken" and not c["exchange"]["key"] and not c.get("api_server", {}).get("enabled")
    assert c["order_types"]["exit"] == "limit" and c["order_types"]["stoploss"] == "market"
    assert min(c["unfilledtimeout"][k] for k in ("entry", "exit")) > 15 and c["stake_amount"] == NNNC_Kraken.LONG_STAKE
