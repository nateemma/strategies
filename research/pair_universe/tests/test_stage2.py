"""070 stage 2 rules on synthetic inputs: no tables, no weights, no freqtrade."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from research.pair_universe import stage2 as S


def _t(profit_abs, stake=150.0):
    return SimpleNamespace(profit_abs=profit_abs, stake=stake)


def test_net5_takes_2x5bp_of_stake_per_trade():
    assert S.net5([]) == 0.0
    assert S.net5([_t(1.0)]) == pytest.approx(1.0 - 0.15)
    assert S.net5([_t(1.0), _t(-2.0, stake=300.0)]) == pytest.approx(0.85 + (-2.0 - 0.30))


def test_pairs_under_15_trades_are_not_ranked():
    scores = {"A/USDT": {"trades": 14, "net5": 999.0}, "B/USDT": {"trades": 15, "net5": -1.0}}
    sel, unranked = S.rank(scores)
    assert sel == ["B/USDT"] and unranked == ["A/USDT"]


def test_top_10_by_net5_ties_by_pair_name():
    scores = {f"P{i:02d}/USDT": {"trades": 20, "net5": float(i)} for i in range(20)}
    scores["P00/USDT"]["net5"] = scores["P19/USDT"]["net5"] = scores["P10/USDT"]["net5"] = 10.0   # a three-way tie at the cut
    sel, _ = S.rank(scores)
    # P18..P11 (8 pairs), then two of the 10.0 tie {P00, P10, P19} by name: P00, P10; P19 misses the cut
    assert sel == [f"P{i}/USDT" for i in range(18, 10, -1)] + ["P00/USDT", "P10/USDT"]
    assert sel == S.rank(dict(reversed(list(scores.items()))))[0]  # input order never matters


def test_fewer_than_10_rankable_selects_all_rankable():
    scores = {f"P{i}/USDT": {"trades": 15 + i, "net5": float(i)} for i in range(4)}
    assert S.rank(scores)[0] == ["P3/USDT", "P2/USDT", "P1/USDT", "P0/USDT"]


def test_random_universes_seeds_701_710_from_the_eligible_20():
    el = [f"X{i:02d}/USDT" for i in range(20)]
    u = S.random_universes(el)
    assert sorted(u) == list(range(701, 711))
    for pairs in u.values():
        assert len(pairs) == 10 and len(set(pairs)) == 10 and set(pairs) <= set(el)
    assert u == S.random_universes(list(reversed(el)))          # deterministic, order-free
    assert len({tuple(v) for v in u.values()}) > 1


def _per(sel, cur, rnd, folds):
    return {f: {"selected": sel, "current": cur, "random": list(rnd)} for f in folds}


def test_both_halves_pass_and_fail():
    rnd = [0.0] * 10
    ok = _per(2.0, 1.0, rnd, S.EARLY) | _per(2.0, 1.0, rnd, S.LATE)
    assert S.both_halves(ok)["verdict"] == "PASS"
    late_cur = _per(2.0, 1.0, rnd, S.EARLY) | _per(2.0, 3.0, rnd, S.LATE)          # late loses to CURRENT
    r = S.both_halves(late_cur)
    assert r["verdict"] == "FAIL" and r["halves"]["early"]["pass"] and not r["halves"]["late"]["pass"]
    early_rnd = _per(2.0, 1.0, [5.0] * 10, S.EARLY) | _per(2.0, 1.0, rnd, S.LATE)  # early loses to the random mean
    r = S.both_halves(early_rnd)
    assert r["verdict"] == "FAIL" and not r["halves"]["early"]["beats_random_mean"]
    tie = _per(1.0, 1.0, rnd, S.EARLY) | _per(2.0, 1.0, rnd, S.LATE)                # strict >
    assert S.both_halves(tie)["verdict"] == "FAIL"


def test_random_mean_is_over_seeds_of_half_sums():
    rnd = [float(i) for i in range(10)]
    r = S.both_halves(_per(0.0, 0.0, rnd, S.EARLY) | _per(0.0, 0.0, rnd, S.LATE))
    assert r["halves"]["early"]["random_mean"] == pytest.approx(4.5 * len(S.EARLY))


def test_both_halves_refuses_missing_folds():
    with pytest.raises(S.Refused):
        S.both_halves(_per(1.0, 0.0, [0.0] * 10, S.EARLY))


# ------------------------------------------------------------------------------------------------ refusals

@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    book = {"book": S.BOOK, "whitelist": ["A/USDT"], "folds": {"f00": {"test_start": "2023-01-01", "test_end": "2023-04-01",
                                                                       "model_key": "k", "class": "C_f00"}}}
    (tmp_path / "book.json").write_text(json.dumps(book))
    (tmp_path / "stage1.json").write_text(json.dumps({"folds": {"f00": {"eligible": ["A", "B"]}}}))
    for name, f in (("BOOK_FILE", "book.json"), ("STAGE1", "stage1.json"), ("REPRO", "repro.json"), ("SELECTION", "sel.json"),
                    ("COMPARE", "cmp.json"), ("VERDICT", "verdict.json"), ("TABLES_MANIFEST", "tables.json")):
        monkeypatch.setattr(S, name, tmp_path / f)
    monkeypatch.setattr(S, "DATA", tmp_path / "data")
    monkeypatch.setattr(S, "gpu_job_running", lambda: False)
    return tmp_path


@pytest.mark.parametrize("cmd", ["select", "compare", "verdict"])
def test_refuses_without_reproduction(sandbox, cmd):
    assert S.main([cmd]) == 2


@pytest.mark.parametrize("cmd", ["select", "compare", "verdict"])
def test_refuses_when_instrument_failed(sandbox, cmd):
    (sandbox / "repro.json").write_text(json.dumps({"status": "INSTRUMENT_FAILED"}))
    assert S.main([cmd]) == 2


def test_select_refuses_missing_tables(sandbox):
    (sandbox / "repro.json").write_text(json.dumps({"status": "PASS"}))
    assert S.main(["select", "--run", "t1"]) == 2


def test_compare_refuses_missing_tables(sandbox):
    (sandbox / "repro.json").write_text(json.dumps({"status": "PASS"}))
    (sandbox / "sel.json").write_text(json.dumps({"run": "t1", "folds": {"f00": {"selected": ["A/USDT"]}}}))
    assert S.main(["compare", "--run", "t1"]) == 2


def test_compare_refuses_selection_from_another_run(sandbox):
    (sandbox / "repro.json").write_text(json.dumps({"status": "PASS"}))
    (sandbox / "sel.json").write_text(json.dumps({"run": "other", "folds": {}}))
    assert S.main(["compare", "--run", "t1"]) == 2


def test_verdict_refuses_incomplete_compare(sandbox):
    (sandbox / "repro.json").write_text(json.dumps({"status": "PASS"}))
    assert S.main(["verdict"]) == 2                                     # no compare file
    (sandbox / "cmp.json").write_text(json.dumps({"run": "t1", "folds": {}}))
    assert S.main(["verdict"]) == 2                                     # f00 missing


def test_tables_refuses_while_gpu_job_runs(sandbox, monkeypatch):
    monkeypatch.setattr(S, "gpu_job_running", lambda: True)
    assert S.main(["tables", "--next"]) == 2


def test_tables_needs_one_fold(sandbox):
    assert S.main(["tables"]) == 2


def test_run_table_without_manifest_entry_is_refused(sandbox):
    with pytest.raises(S.Refused):
        S.load_run_table("t1", json.loads((sandbox / "book.json").read_text()), "f00", "trail")


def test_trail_window_is_365_days_before_test_start():
    s, e = S.trail_window("2023-01-01")
    assert str(s.date()) == "2022-01-01" and str(e.date()) == "2023-01-01"


def test_with_bars_drops_pairs_with_no_candles_in_the_window(tmp_path):
    import numpy as np

    def bars(p, a, b):
        np.savez(tmp_path / f"{p.replace('/', '_')}.npz", dates=np.arange(np.datetime64(a), np.datetime64(b), np.timedelta64(15, "m")))

    bars("A/USDT", "2022-12-01", "2023-05-01")
    bars("X/USDT", "2023-07-14", "2023-08-01")          # listed after the window (XRP/USDT on binance.us)
    bars("B/USDT", "2023-03-31T23:45", "2023-04-02")     # one bar inside, at the window's last slot
    got = S.with_bars(["A/USDT", "B/USDT", "X/USDT"], tmp_path, "2023-01-01", "2023-04-01")
    assert got == ["A/USDT", "B/USDT"]
