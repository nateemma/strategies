"""The walk's mechanics (042 research R1, R2, R7; FR-009, FR-010)."""
from __future__ import annotations

import numpy as np

from research.rules_sandbox import books as B
from research.rules_sandbox import replay as R
from research.rules_sandbox.tests.conftest import flat_bars
from utils.ExitPolicy import ExitParams

PARAMS = ExitParams(stoploss_grace_hours=24.0, stoploss_grace_level=-0.27, take_profit=0.022)


def _pair(signal, volume=1000.0, n=400, **kw):
    b, v, d = flat_bars(n, volume=volume)
    return R.PairInput(b, v, d, np.asarray(signal), **kw)


def _run(pairs, ex=R.Execution(), end=390, **kw):
    wl = list(pairs)
    return R.run(pairs, wl, dict.fromkeys(wl, 10), dict.fromkeys(wl, end), PARAMS, None, ex, **kw)


def test_entry_fills_the_next_bars_open():
    r = _run({"A/USDT": _pair([20])})
    assert r.trades[0].entry_bar == 21


def test_one_position_per_pair():
    r = _run({"A/USDT": _pair([20, 25, 30])})
    assert len(r.trades) == 1 and r.counts["busy"] == 2


def test_max_open_trades_in_whitelist_order():
    pairs = {f"P{i}/USDT": _pair([20]) for i in range(3)}
    r = _run(pairs, R.Execution(max_open=2))
    assert [t.pair for t in r.trades] == ["P0/USDT", "P1/USDT"] and r.counts["no_slot"] == 1


def _exits_on_bar_40(signal=(20,)):
    p = _pair(list(signal))
    p.bars.high[40] = 110.0  # ROI on bar 40
    return p


def test_open_trades_exit_before_any_new_entry_on_the_bar_whatever_the_whitelist_order():
    """Backtesting._time_pair_generator_det: pairs with open trades first (research R1)."""
    for wl in (["A/USDT", "B/USDT"], ["B/USDT", "A/USDT"]):
        pairs = {"A/USDT": _exits_on_bar_40(), "B/USDT": _pair([39])}
        r = R.run(pairs, wl, dict.fromkeys(wl, 10), dict.fromkeys(wl, 390), PARAMS, 0.05, R.Execution(max_open=1), use_suppression=False)
        assert sorted(t.pair for t in r.trades) == ["A/USDT", "B/USDT"], wl


def test_a_trade_opened_and_closed_on_one_bar_frees_its_slot_only_for_later_pairs():
    def same_bar():
        p = _pair([39])
        p.bars.high[40] = 110.0
        return p

    wl = ["A/USDT", "B/USDT"]
    first = R.run({"A/USDT": same_bar(), "B/USDT": _pair([39])}, wl, dict.fromkeys(wl, 10), dict.fromkeys(wl, 390), PARAMS, 0.05,
                  R.Execution(max_open=1), use_suppression=False)
    assert first.counts["no_slot"] == 1  # the 1 h minimum hold vetoes ROI on the entry bar, so A stays open


def test_entries_on_one_bar_follow_the_whitelist():
    wl = ["B/USDT", "A/USDT"]
    r = R.run({"A/USDT": _pair([20]), "B/USDT": _pair([20])}, wl, dict.fromkeys(wl, 10), dict.fromkeys(wl, 390), PARAMS, None,
              R.Execution(max_open=1))
    assert [t.pair for t in r.trades] == ["B/USDT"]


def test_stake_capped_by_liquidity():
    r = _run({"A/USDT": _pair([20], volume=50.0)})  # quote volume 5000 -> cap 500
    assert abs(r.trades[0].stake - 500.0) < 1e-9


def test_refused_under_the_quote_volume_floor():
    r = _run({"A/USDT": _pair([20], volume=5.0)})
    assert not r.trades and r.counts["thin"] == 1


def test_refused_under_the_minimum_stake():
    r = _run({"A/USDT": _pair([20], volume=20.0)}, R.Execution(min_quote_volume=1.0, min_stake=250.0))  # cap 200
    assert not r.trades and r.counts["below_min"] == 1


def test_stake_capped_by_the_wallet_and_refused_when_short():
    pairs = {f"P{i}/USDT": _pair([20]) for i in range(3)}
    r = _run(pairs, R.Execution(stake=900.0, wallet=2000.0, tradable_ratio=1.0, max_open=3))
    assert len(r.trades) == 2 and r.counts["no_stake"] == 1


def test_weight_scales_the_stake_within_the_caps():
    r = _run({"A/USDT": _pair([20], weight={20: 2.0 / 3.0})})
    assert abs(r.trades[0].stake - 600.0) < 1e-9


def test_open_trade_force_exited_at_the_last_bar():
    r = _run({"A/USDT": _pair([20])}, end=100)
    assert r.trades[0].exit_reason == "force_exit" and r.trades[0].exit_bar == 101


def test_zero_trade_fold_has_no_return():
    r = _run({"A/USDT": _pair([])})
    assert r.wallet_profit_pct is None and not r.trades


def test_signal_outside_the_window_does_not_enter():
    r = _run({"A/USDT": _pair([391, 395])}, end=390)
    assert not r.trades


def test_pair_absent_from_the_window_has_no_entries(fixture_cache, book_g24):
    book = dict(book_g24)
    book["whitelist"] = book["whitelist"] + ["XRP/USDT"]  # no rows in the fixture's table
    res, _ = B.replay_fold(book, "f00")
    assert res.trades and "XRP/USDT" not in {t.pair for t in res.trades}


def test_warm_up_bar_with_no_score_produces_no_entry(fixture_cache, book_width):
    ctx = B.context(book_width, "f00")
    nan_rows = ctx.table["bb_width"].isna().to_numpy()
    assert not (ctx.mask & nan_rows).any()


def test_held_pair_add_averages_the_rate_and_restarts_the_clock():
    def rising():
        p = _pair([20, 30], volume=1000.0)
        for x in (p.bars.open, p.bars.high, p.bars.low, p.bars.close):
            x[31:] = 100.5  # in profit after fees at the add, under the take-profit
        return p

    r = _run({"A/USDT": rising()}, add=R.HeldAdd())
    t = r.trades[0]
    assert t.add_bar == 31 and r.counts["adds"] == 1
    assert abs(t.stake - 1800.0) < 1e-9 and 100.0 < t.open_rate < 100.5


def test_held_pair_add_needs_a_profit_when_in_profit_only():
    r = _run({"A/USDT": _pair([20, 30])}, add=R.HeldAdd())  # flat: not in profit after fees
    assert r.trades[0].add_bar is None and r.counts["adds"] == 0


def test_held_pair_add_refused_while_too_young():
    def rising():
        p = _pair([20, 21])
        for x in (p.bars.open, p.bars.high, p.bars.low, p.bars.close):
            x[22:] = 100.5
        return p

    r = _run({"A/USDT": rising()}, add=R.HeldAdd(min_age_hours=5.0))
    assert r.trades[0].add_bar is None
