"""The rule library (042 FR-013 to FR-015, FR-025, FR-026, FR-033)."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.rules_sandbox import books as B
from research.rules_sandbox import records as REC
from research.rules_sandbox import rules as RU

SRC = Path(RU.__file__)


def _ctx(n=4000, pairs=("A/USDT", "B/USDT"), score=None, entry_score="p_buy", startup=True):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", periods=n, freq="15min", tz="UTC")
    rows = pd.concat([pd.DataFrame({"pair": p, "date": dates}) for p in pairs], ignore_index=True)
    rows["volume"] = 1.0
    s = rng.random(len(rows)) if score is None else score
    book = {"book": "t", "entry_score": entry_score, "folds": {"f00": {"train_timerange": "x", "threshold": 0.5}}}
    st = None
    if startup:
        sd = pd.date_range(end=dates[0] - pd.Timedelta("15min"), periods=64, freq="15min", tz="UTC")
        st = pd.concat([pd.DataFrame({"pair": p, "date": sd, "score": rng.random(64)}) for p in pairs], ignore_index=True)
    return RU.Context(book, "f00", 1, rows, s > 0.5, np.ones(len(rows)), s, st, {}, pd.Series(rng.random(n) * 2.7, index=dates))


def test_null_rule_changes_nothing():
    c = _ctx()
    e = RU.get("null").run(c)
    assert np.array_equal(e.mask, c.mask) and np.array_equal(e.weights, c.weights) and not e.exit_rules


def test_null_rule_replay_is_byte_identical_to_control(fixture_cache, book_g24):
    a, _ = B.replay_fold(book_g24, "f00")
    b, live = B.replay_fold(book_g24, "f00", [{"name": "null", "params": {}}])
    assert a.trades and REC.trades_hash(a.trades) == REC.trades_hash(b.trades)
    assert live["signals_removed"] == live["signals_added"] == live["stakes_resized"] == 0


def test_gate_removes_entries_and_liveness_counts_them(fixture_cache, book_g24):
    res, live = B.replay_fold(book_g24, "f00", [{"name": "volreg_gate", "params": {"threshold": 1e9}}])
    assert live["signals_removed"] == live["signals_base"] > 0 and not res.trades


def test_unknown_rule_refused():
    with pytest.raises(RU.RuleRefused):
        RU.get("no_such_rule")


def test_needs_enforced():
    c = _ctx(startup=False)
    with pytest.raises(RU.RuleRefused, match="startup"):
        RU.get("rate_cap", rate=0.1).run(c)


def test_score_rule_refused_without_a_declared_score():
    with pytest.raises(RU.RuleRefused, match="ENTRY_SCORE"):
        RU.get("rate_cap", rate=0.1).run(_ctx(entry_score=None))


def test_rate_cap_only_tightens_and_matches_the_strategys_rule():
    c = _ctx()
    e = RU.get("rate_cap", rate=0.1).run(c)
    assert not (e.mask & ~c.mask).any() and (c.mask & ~e.mask).any()
    rows = c.table["pair"].to_numpy() == "A/USDT"
    st = c.startup.loc[c.startup["pair"] == "A/USDT", "score"].to_numpy()
    p = np.r_[st, c.score[rows]]
    cap = pd.Series(p).rolling(2880, min_periods=672).quantile(0.9).shift(1).to_numpy()[64:]
    want = c.mask[rows] & ~(np.isfinite(cap) & ~(c.score[rows] >= cap))
    assert np.array_equal(e.mask[rows], want)


def test_seed_average_needs_every_seed_and_counts_a_gap():
    c = _ctx(n=200)
    other = c.table.assign(p_buy=0.9).iloc[10:]  # the first 10 bars of pair A have no second seed
    c.table["p_buy"] = 0.9
    c.others = {2: (other, None)}
    e = RU.get("seed_average", seeds=(1, 2), threshold=0.8).run(c)
    assert not e.mask[:10].any() and e.mask[10:].all() and np.isnan(e.score[:10]).all()


def test_width_sizer_weights_are_capital_neutral_at_the_share():
    s = np.r_[np.full(100, 0.9), np.full(100, 0.1)]
    c = _ctx(n=100, score=s)
    e = RU.get("width_sizer").run(c)
    assert np.isclose(e.weights[0], 4 / 3) and np.isclose(e.weights[-1], 2 / 3) and np.isclose(e.weights.mean(), 1.0)


def test_exit_rules_pass_through_to_the_replay():
    assert RU.get("atr_take_profit", k=3.0).run(_ctx(n=10, startup=False)).exit_rules == {"take_profit_atr_mult": 3.0}
    assert RU.get("grace", hours=12.0).run(_ctx(n=10, startup=False)).exit_rules == {"grace_hours": 12.0}


@pytest.mark.parametrize("name,params", [("null", {}), ("volreg_gate", {}), ("rate_cap", {"rate": 0.1}), ("width_sizer", {}),
                                         ("atr_take_profit", {"k": 3.0}), ("grace", {"hours": 12.0})])
def test_every_library_rule_passes_the_lookahead_check(name, params):
    RU.check_lookahead(RU.get(name, **params), _ctx())


def test_seed_average_passes_the_lookahead_check():
    c = _ctx(n=800)
    c.table["p_buy"] = c.score
    c.others = {2: (c.table.assign(p_buy=c.score[::-1]), None)}
    RU.check_lookahead(RU.get("seed_average", seeds=(1, 2)), c)


def test_a_peeking_rule_is_refused():
    def peek(ctx):  # today's entry depends on tomorrow's score: only visible when later bars are removed
        s = pd.Series(ctx.score).shift(-1).fillna(0.0).to_numpy()
        return RU.Effect(ctx.mask & (s > 0.5), ctx.weights, ctx.score)

    RU.register("_peek", "gate", (), peek)
    with pytest.raises(RU.LookaheadRefused, match="future"):
        RU.check_lookahead(RU.get("_peek"), _ctx())
    RU._LIBRARY.pop("_peek")


def test_no_pair_literals_in_rule_code():
    pairs = [n.value for n in ast.walk(ast.parse(SRC.read_text())) if isinstance(n, ast.Constant) and isinstance(n.value, str) and "/USDT" in n.value]
    assert pairs == []
