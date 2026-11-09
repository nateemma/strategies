import copy

import pytest

from research.leak_oracle import common as C
from research.leak_oracle import verdict as V


def _era(net, n=100, ba=None, per_trade=None):
    e = {"n_trades": n, "net5": net, "gross": net + 1, "net5_per_trade": per_trade if per_trade is not None else net / max(n, 1)}
    if ba is not None:
        e["skill"] = {"BA": ba}
    return e


def _cells(net_by_prefix: dict[str, float], ba_by_prefix: dict[str, float], off_net=-10.0):
    pr = C.prereg()
    cells = {"off": {"eras": {e: _era(off_net) for e in C.ERAS}},
             "perfect": {"eras": {e: _era(net_by_prefix["perfect"], ba=1.0) for e in C.ERAS}}}
    for model in ("flip", "magnitude"):
        for prefix, _ in V.ladder(pr, model)[:-1]:
            for s in range(1, 6):
                cells[f"{prefix}_s{s}"] = {"eras": {e: _era(net_by_prefix[prefix] + 0.1 * s, ba=ba_by_prefix[prefix])
                                                    for e in C.ERAS}}
    return pr, cells


def _mag_ladder(pr):
    return [p for p, _ in V.ladder(pr, "magnitude")]


def test_break_even_is_lowest_level_from_which_all_higher_pass():
    pr = C.prereg()
    prefixes = {p for m in ("flip", "magnitude") for p, _ in V.ladder(pr, m)}
    nets = {p: -20.0 for p in prefixes}
    bas = {p: 0.5 for p in prefixes}
    for p, nom in V.ladder(pr, "magnitude"):
        bas[p] = nom
        nets[p] = 50.0 if nom >= 0.70 else -20.0
    nets["mag_b60"] = 50.0  # an isolated pass below a failing level does not count
    pr, cells = _cells(nets, bas)
    be = V.break_even(cells, "late", "magnitude", pr)
    assert be["B"] == 0.70 and not be["none"]


def test_perfect_failing_means_none():
    pr = C.prereg()
    prefixes = {p for m in ("flip", "magnitude") for p, _ in V.ladder(pr, m)}
    pr, cells = _cells({p: 5.0 for p in prefixes} | {"perfect": -1.0}, {p: 0.6 for p in prefixes})
    assert V.break_even(cells, "E0", "magnitude", pr)["none"]


def test_four_of_five_seeds_required():
    st = {"n_seeds": 5, "diff_mean": 1.0, "n_pos_diff": 3, "net_mean": 1.0, "n_pos_net": 5}
    assert not V.passes(st)
    assert V.passes(dict(st, n_pos_diff=4))
    assert not V.passes(dict(st, net_mean=-0.1, n_pos_net=4))


def test_zero_trade_cell_is_flagged_and_verdict_inconclusive():
    pr = C.prereg()
    prefixes = {p for m in ("flip", "magnitude") for p, _ in V.ladder(pr, m)}
    pr, cells = _cells({p: 50.0 for p in prefixes}, {p: 0.6 for p in prefixes})
    cells["mag_b55_s3"]["eras"]["early"]["n_trades"] = 0
    be = V.break_even(cells, "early", "magnitude", pr)
    assert be["zero_trade"]
    per_era = {e: {"magnitude": V.break_even(cells, e, "magnitude", pr)} for e in C.ERAS}
    ach = {"logistic": {e: {"BA": 0.99, "ci95": [0.98, 1.0], "n_candidates": 1000} for e in C.ERAS}}
    assert V.decide(per_era, ach, pr) == "INCONCLUSIVE"


@pytest.mark.parametrize("ba, ci_hi, want", [(0.75, 0.80, "BUILD"), (0.55, 0.60, "DONT_BUILD"), (0.68, 0.72, "INCONCLUSIVE")])
def test_decide(ba, ci_hi, want):
    pr = C.prereg()
    per_era = {e: {"magnitude": {"B": 0.70, "none": False, "zero_trade": False}} for e in C.ERAS}
    ach = {"logistic": {e: {"BA": ba, "ci95": [ba - 0.05, ci_hi], "n_candidates": 1000} for e in C.ERAS},
           "null": {e: {"BA": 0.5, "ci95": [0.45, 0.55], "n_candidates": 1000} for e in C.ERAS}}
    assert V.decide(per_era, ach, pr) == want


def test_verdict_refuses_when_rule_uncommitted(tmp_path):
    fake = tmp_path / "preregistration.json"
    assert C.refusals([], prereg=fake) == [f"{fake} missing"]
