"""048 R3: the independent dymi_period formula reproduces the 037 cache's flag in-sample (>= 99.9%)."""
import numpy as np
import pandas as pd
import pytest

from research.burst_forward import common as C
from research.burst_forward.dymi import pair_series


@pytest.mark.parametrize("pair", C.PAIRS)
def test_matches_cache(pair):
    from research.indicator_screen import harvest as H

    c = H.read_cache(f"{pair}/USDT", ["base:dymi_period", "meta:data_ok"])
    c["date"] = pd.to_datetime(c["date"], utc=True)
    c = c[(c["date"] >= "2026-06-02") & (c["meta:data_ok"] > 0)]
    s = pair_series(pair)
    m = c.merge(s, on="date")
    assert len(m) > 0.95 * len(c)
    agree = ((m["base:dymi_period"] < 14) == (m["dymi_period"] < 14)).mean()
    assert agree >= 0.999, agree
