"""054: the depth sizer's stake algebra, causal feature lookup, tags, joint normalisation and placebo."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "NNNC"))

import _burst_sizer as B  # noqa: E402
import _depth_sizer as D  # noqa: E402

KEY = "20210101-20230101"


class _Book:
    MODEL_TRAIN_TIMERANGE = KEY
    curr_pair = "SOL/USDT"

    def __init__(self, mask):
        self._mask = np.asarray(mask, bool)

    def get_entry_conditions(self, dataframe):
        self._st_tags = np.array(["gbb:model" if m else "" for m in self._mask], dtype=object)
        return pd.Series(self._mask, index=dataframe.index)

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        return proposed_stake


@pytest.fixture
def feature(tmp_path):
    dates = pd.date_range("2023-01-01", periods=8, freq="15min", tz="UTC")
    vals = [0.0, -1.0, 0.0, -1.0, np.nan, -1.0, 0.0, 0.0]
    p = tmp_path / "f.feather"
    pd.DataFrame({"date": dates, "D3_mkt": vals}).to_feather(p)
    D._CACHE.clear()
    return str(p), dates


def _df(dates):
    return pd.DataFrame({"date": dates, "dymi_period": [7.0, 14.0, 7.0, 14.0, 7.0, 14.0, 7.0]})


def make(path, cls_bases, **attrs):
    return type("Arm", cls_bases, {"DEPTH_FEATURE": path, **attrs})


def test_causal_lookup_uses_bar_close(feature):
    path, dates = feature
    Arm = make(path, (D.DepthSizerMixin, _Book), DEPTH_SHARES={KEY: 0.25})
    st = Arm([True] * 7)
    st.get_entry_conditions(_df(dates[:7]))
    # row t reads the value at t + 15 min: values[1:] = -1, 0, -1, nan, -1, 0, 0
    assert list(st._st_tags) == [f"gbb:model:{x}" for x in ("thin", "deep", "thin", "deep", "thin", "deep", "deep")]


def test_capital_neutral_and_neutral_weights(feature):
    path, _ = feature
    s = 0.3
    Arm = make(path, (D.DepthSizerMixin, _Book), DEPTH_SHARES={KEY: s})
    st = Arm([True])
    hi, lo = st.stake_weight("g:thin"), st.stake_weight("g:deep")
    assert hi / lo == pytest.approx(2.0) and s * hi + (1 - s) * lo == pytest.approx(1.0)
    assert st.custom_stake_amount("X", None, 1, 100.0, 1, 1e9, 1, "g:thin", "long") == pytest.approx(100 * hi)
    assert st.custom_stake_amount("X", None, 1, 1e9, 1, 50.0, 1, "g:thin", "long") == 50.0
    st.DEPTH_WEIGHTS = (1.0, 1.0)
    assert st.stake_weight("g:thin") == st.stake_weight("g:deep") == pytest.approx(1.0)


def test_joint_normalised_and_applied_once(feature):
    path, dates = feature
    sd, sb, sbd = 0.3, 0.25, 0.15
    Arm = make(path, (D.DepthSizerMixin, B.BurstSizerMixin, _Book),
               DEPTH_JOINT={KEY: (sd, sb, sbd)}, DEPTH_WITH_BURST=True, BURST_SHARES={KEY: 0.25})
    st = Arm([True] * 7)
    st.get_entry_conditions(_df(dates[:7]))
    assert st._st_tags[0] == "gbb:model:burst:thin" and st._st_tags[1] == "gbb:model:calm:deep"
    w = {t: st.stake_weight(t) for t in ("g:burst:thin", "g:calm:thin", "g:burst:deep", "g:calm:deep")}
    e = sbd * w["g:burst:thin"] + (sd - sbd) * w["g:calm:thin"] + (sb - sbd) * w["g:burst:deep"] \
        + (1 - sd - sb + sbd) * w["g:calm:deep"]
    assert e == pytest.approx(1.0)
    assert w["g:burst:thin"] / w["g:calm:deep"] == pytest.approx(4.0)
    assert st.custom_stake_amount("X", None, 1, 100.0, 1, 1e9, 1, "g:burst:thin", "long") == pytest.approx(100 * w["g:burst:thin"])


def test_placebo_market_wide_and_share(feature):
    path, _ = feature
    dates = pd.date_range("2023-01-01", periods=20000, freq="15min", tz="UTC")
    Arm = make(path, (D.DepthSizerMixin, _Book), DEPTH_SHARES={KEY: 0.3}, DEPTH_SOURCE="placebo")
    a, b = Arm([True]), Arm([True])
    b.curr_pair = "XRP/USDT"
    fa, fb = a.depth_flag(pd.DataFrame({"date": dates})), b.depth_flag(pd.DataFrame({"date": dates}))
    assert (fa == fb).all() and abs(fa.mean() - 0.3) < 0.02


def test_missing_key_and_file_raise(feature, tmp_path):
    path, dates = feature
    Arm = make(path, (D.DepthSizerMixin, _Book), DEPTH_SHARES={})
    with pytest.raises(KeyError):
        Arm([True]).stake_weight("g:thin")
    Bad = make(str(tmp_path / "nope.feather"), (D.DepthSizerMixin, _Book), DEPTH_SHARES={KEY: 0.3})
    with pytest.raises(FileNotFoundError):
        Bad([True] * 7).get_entry_conditions(_df(dates[:7]))


@pytest.fixture
def share_file(tmp_path):
    p = tmp_path / "s.feather"
    pd.DataFrame({"date": pd.to_datetime(["2023-01-01 00:00", "2023-01-01 01:00"], utc=True),
                  "s_d": [0.2, 0.5], "s_b": [0.3, 0.3], "s_bd": [0.1, 0.2]}).to_feather(p)
    return str(p)


def test_share_file_uses_entry_time(feature, share_file):
    path, _ = feature
    Arm = make(path, (D.DepthSizerMixin, _Book), DEPTH_SHARE_FILE=share_file)
    st = Arm([True])
    t0, t1 = pd.Timestamp("2023-01-01 00:30", tz="UTC"), pd.Timestamp("2023-01-01 01:00", tz="UTC")
    a = st.custom_stake_amount("X", t0, 1, 100.0, 1, 1e9, 1, "g:thin", "long")
    b = st.custom_stake_amount("X", t1, 1, 100.0, 1, 1e9, 1, "g:thin", "long")
    assert a == pytest.approx(100 * 2 / 1.2) and b == pytest.approx(100 * 2 / 1.5)
    with pytest.raises(KeyError):
        st.custom_stake_amount("X", pd.Timestamp("2022-12-31", tz="UTC"), 1, 100.0, 1, 1e9, 1, "g:thin", "long")


def test_share_file_joint_and_placebo(feature, share_file):
    path, _ = feature
    Arm = make(path, (D.DepthSizerMixin, B.BurstSizerMixin, _Book), DEPTH_SHARE_FILE=share_file,
               DEPTH_WITH_BURST=True, BURST_SHARES={KEY: 0.25})
    st = Arm([True])
    t = pd.Timestamp("2023-01-01 01:15", tz="UTC")
    sd, sb, sbd = 0.5, 0.3, 0.2
    vals = {}
    for tag in ("g:burst:thin", "g:calm:thin", "g:burst:deep", "g:calm:deep"):
        vals[tag] = st.custom_stake_amount("X", t, 1, 1.0, 0, 1e9, 1, tag, "long")
    e = sbd * vals["g:burst:thin"] + (sd - sbd) * vals["g:calm:thin"] + (sb - sbd) * vals["g:burst:deep"] \
        + (1 - sd - sb + sbd) * vals["g:calm:deep"]
    assert e == pytest.approx(1.0)
    P = make(path, (D.DepthSizerMixin, _Book), DEPTH_SHARE_FILE=share_file, DEPTH_SOURCE="placebo")
    dates = pd.date_range("2023-01-01 01:00", periods=20000, freq="15min", tz="UTC")
    assert abs(P([True]).depth_flag(pd.DataFrame({"date": dates})).mean() - 0.5) < 0.02
