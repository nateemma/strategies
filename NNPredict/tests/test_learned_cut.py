"""125: the band-width cut learned in training, its refusal without a file, and the sizer's warning when its dates have no cut.

    ../../.venv/bin/python -m pytest NNPredict/tests/test_learned_cut.py -q
"""
import json
import logging
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from _atr_sizer import AtrSizerMixin, bb_width_last  # noqa: E402
from _learned_cut import LearnedCutMixin  # noqa: E402


def candles(seed, n=600):
    c = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, .003, n)))
    return pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC"), "open": c, "high": c, "low": c, "close": c,
                         "volume": np.where(np.arange(n) % 7 == 0, 0.0, 1.0)})


class Below:
    """stands for the rest of the strategy: signals on every fifth bar, stakes handed through"""
    timeframe = "15m"

    def get_entry_conditions(self, d):
        return pd.Series(np.arange(len(d)) % 5 == 0, index=d.index)

    def custom_stake_amount(self, pair, t, rate, stake, *a, **k):
        return stake


class Book(LearnedCutMixin, AtrSizerMixin, Below):
    ATR_WEIGHTS, ATR_SOURCE = (1.0, 0.0), "bbw"


def book(path):
    s = Book()
    s.get_model_path = lambda: str(path / "model.safetensors")
    s.df_array = [candles(1), candles(2)]
    return s


def test_the_cut_is_the_median_width_of_the_training_signals(tmp_path):
    s = book(tmp_path)
    s._learn_due = True
    s.get_entry_conditions(s.df_array[0])
    w = [bb_width_last(d.iloc[:i + 1]) for d in s.df_array for i in range(20, 600) if i % 5 == 0 and i % 7]
    x = json.loads((tmp_path / "calibration.json").read_text())
    assert x["signals"] == len(w) and x["cut"] == pytest.approx(np.median(w)) and s.ATR_CUTS == {None: x["cut"]}
    d = s.df_array[0]
    s.dp = NS(get_analyzed_dataframe=lambda p, tf: (d, None))
    want = 150.0 if bb_width_last(d) > x["cut"] else 0.0
    assert s.custom_stake_amount("X/USDT", None, 1.0, 150.0, None, 2500.0, 1.0, "t", "long") == want


def test_a_model_without_its_numbers_is_refused(tmp_path):
    s = book(tmp_path)
    with pytest.raises(ValueError, match="calibration.json is missing"):
        s.get_entry_conditions(s.df_array[0])


def test_the_sizer_says_once_that_it_has_no_cut(caplog):
    class Old(AtrSizerMixin, Below):
        ATR_CUTS = {"known": None}

    with caplog.at_level(logging.WARNING):
        s = Old()
        s.MODEL_TRAIN_TIMERANGE = "known"               # None on purpose: quiet
        assert s.atr_weight("X/USDT") == 1.0 and not caplog.records
        s.MODEL_TRAIN_TIMERANGE = "other dates"
        assert s.atr_weight("X/USDT") == s.atr_weight("X/USDT") == 1.0
    assert len(caplog.records) == 1 and "other dates" in caplog.text


def test_the_other_two_books_learn_and_keep_no_hand_set_threshold(monkeypatch):
    for p in ("NNMT", "NNNC"):
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / p))
    from _calibration import CalibrationMixin
    from NNMT_Width import NNMT_Width
    from NNNC_BinanceUS import NNNC_BinanceUS

    assert NNMT_Width.SIZER_THRESHOLDS == {}
    for c in (NNMT_Width, NNNC_BinanceUS):
        assert c.LEARNED is None and c.get_entry_conditions is CalibrationMixin.get_entry_conditions
