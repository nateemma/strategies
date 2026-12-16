"""077 cash-hurdle goals: period cash and floor arithmetic (specs/077-cash-hurdle-goals/tasks.md T006, T008)."""
import pandas as pd
import pytest

from research.cash_hurdle import cash


def test_carry_forward_over_holiday_and_weekend():
    r = cash.rates()
    # 2023-12-25 (Christmas, blank) and the weekend before take the last published rate (Fri 2023-12-22)
    assert r[pd.Timestamp("2023-12-23")] == r[pd.Timestamp("2023-12-22")]
    assert r[pd.Timestamp("2023-12-25")] == r[pd.Timestamp("2023-12-22")]
    assert not r.isna().any()


def test_cash_pct_equals_hand_mean():
    raw = pd.read_csv(cash.RAW)
    raw = raw.set_index(pd.to_datetime(raw.iloc[:, 0])).iloc[:, 1]
    raw = pd.to_numeric(raw, errors="coerce")
    # Mon 2024-03-04 .. Sun 2024-03-10: 5 published days, Sat/Sun carry Friday's rate
    days = [raw["2024-03-04"], raw["2024-03-05"], raw["2024-03-06"], raw["2024-03-07"], raw["2024-03-08"],
            raw["2024-03-08"], raw["2024-03-08"]]
    assert cash.cash_pct("2024-03-04", "2024-03-11") == pytest.approx(sum(days) / 7, abs=1e-9)


def test_refuses_beyond_coverage():
    last = cash.rates().index[-1]
    with pytest.raises(cash.CoverageError):
        cash.cash_pct(last - pd.Timedelta(days=10), last + pd.Timedelta(days=5))
    with pytest.raises(cash.CoverageError):
        cash.cash_pct("2020-01-01", "2020-02-01")


def test_half_periods():
    hp = cash.half_periods()
    assert hp["early"] == ("2023-01-01", "2024-12-21")
    assert hp["late"] == ("2024-12-21", "2026-09-07")


def _floor_for(excess_early, excess_late, trades=None):
    hp = cash.half_periods()
    c = {h: cash.cash_pct(*hp[h]) for h in hp}
    return cash.add_floor({"early": c["early"] + excess_early, "late": c["late"] + excess_late}, trades=trades)


def test_floor_per_half():
    f = _floor_for(3.5, 2.9)
    assert f["halves"]["early"]["met"] and not f["halves"]["late"]["met"] and not f["met"]
    assert f["margin_pts"] == 3.0


def test_floor_exactly_margin_is_met():
    assert _floor_for(3.0, 3.0)["met"]


def test_zero_trade_half_not_met():
    f = _floor_for(5.0, 5.0, trades={"early": 0, "late": 10})
    assert not f["halves"]["early"]["met"] and f["halves"]["late"]["met"] and not f["met"]
