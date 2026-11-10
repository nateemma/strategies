"""046 amendment b150: the realised-multiplier liveness check (instrument ii)."""
import pandas as pd

from research.burst_sizer.instrument import check_liveness_realised


def _book(fold_tags_stakes):
    rows = []
    for i, (fold, tag, stake, ctl) in enumerate(fold_tags_stakes):
        rows.append({"fold_id": fold, "pair": f"P{i}", "open_date": pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(hours=i),
                     "enter_tag": f"gbb:{tag}", "stake_amount": stake, "ctl": ctl})
    df = pd.DataFrame(rows)
    return df.drop(columns="ctl"), df.drop(columns="stake_amount").rename(columns={"ctl": "stake_amount"})


def _rows(fold, n_burst, n_calm, mb=1.6, mc=0.8, ctl=100.0):
    return [(fold, "burst", mb * ctl, ctl)] * n_burst + [(fold, "calm", mc * ctl, ctl)] * n_calm


def test_live_and_dosed():
    bs, ctl = _book(_rows("f00", 5, 10) + _rows("f01", 6, 12))
    r = check_liveness_realised(bs, ctl)
    assert r["ok"] and r["folds_eligible"] == 2 and abs(r["dose"] - 2.0) < 1e-9


def test_pair_mix_does_not_matter_only_multipliers():
    # burst trades on tiny-cap pairs (raw stake lower than calm) but multiplier still higher -> live
    bs, ctl = _book(_rows("f00", 5, 10, ctl=100.0)[:5] + [("f00", "calm", 0.8 * 900, 900.0)] * 10)
    assert check_liveness_realised(bs, ctl)["ok"]


def test_thin_fold_ignored():
    bs, ctl = _book(_rows("f00", 5, 10) + _rows("f01", 2, 10, mb=1.0, mc=1.0))
    r = check_liveness_realised(bs, ctl)
    assert r["folds_eligible"] == 1 and r["ok"]


def test_underdosed_fails():
    bs, ctl = _book(_rows("f00", 5, 10, mb=1.2, mc=0.95))
    assert not check_liveness_realised(bs, ctl)["ok"]


def test_untagged_fails():
    bs, ctl = _book(_rows("f00", 5, 10))
    bs.loc[0, "enter_tag"] = "gbb"
    assert not check_liveness_realised(bs, ctl)["ok"]
