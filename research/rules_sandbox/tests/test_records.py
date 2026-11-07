"""Sandbox output can never be read as a freqtrade arm (042 FR-012, SC-007)."""
from __future__ import annotations

import json
import zipfile

import pytest

from research.rules_sandbox import records as REC
from research.rules_sandbox.manifest import STRAT
from research.rules_sandbox.replay import Result, Trade
import numpy as np


def _result(n=1):
    d = np.datetime64("2023-01-01T00:00:00", "ns")
    t = Trade("A/USDT", 1, 2, d, d + np.timedelta64(15, "m"), 100.0, 101.0, 900.0, 0.008, 7.2, "take_profit")
    return Result([t] * n, 0.07 if n else None, {})


def test_root_inside_the_repository_is_refused():
    with pytest.raises(REC.RecordRefused, match="inside the strategies"):
        REC.write(STRAT / "regime" / "arms", "sbx_x", "f00", _result())


def test_tag_must_carry_the_prefix(tmp_path):
    with pytest.raises(REC.RecordRefused, match="sbx_"):
        REC.write(tmp_path, "cs_aro", "f00", _result())


def test_record_is_marked_and_archive_has_the_trades(tmp_path):
    p = REC.write(tmp_path, "sbx_x", "f00", _result())
    rec = json.loads(p.read_text())
    assert rec["sandbox"] is True and rec["n_trades"] == 1 and rec["returncode"] == 0
    with zipfile.ZipFile(tmp_path / "backtest_results" / rec["result_file"]) as z:
        data = json.loads(z.read(z.namelist()[0]))
    t = data["strategy"][rec["strategy"]]["trades"][0]
    assert {"pair", "open_date", "close_date", "profit_abs", "profit_ratio", "exit_reason", "stake_amount", "enter_tag", "orders"} <= set(t)


def test_zero_trade_fold_has_no_return(tmp_path):
    rec = json.loads(REC.write(tmp_path, "sbx_x", "f00", _result(0)).read_text())
    assert rec["wallet_profit_pct"] is None and rec["n_trades"] == 0 and rec["trades_hash"] is None


def test_no_sandbox_record_among_the_freqtrade_arms():
    assert not list((STRAT / "regime" / "arms").glob(f"{REC.PREFIX}*"))
