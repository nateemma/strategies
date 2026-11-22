import pandas as pd
import pytest

from research.venue_kraken.tiers import tier, with_tiers


def test_tier_boundaries():
    assert tier(0)["taker"] == pytest.approx(0.008)
    assert tier(2499.99)["min_usd"] == 0
    assert tier(2500)["taker"] == pytest.approx(0.006)
    assert tier(60000) == {"min_usd": 50000, "maker": pytest.approx(0.0015), "taker": pytest.approx(0.003)}


def test_previous_month_volume_sets_the_tier():
    t = pd.DataFrame({"open_date": ["2025-01-05", "2025-01-20", "2025-02-03"], "stake_amount": [20000.0, 20000.0, 100.0],
                      "profit_abs": [0.0, 0.0, 0.0], "era": "late"})
    x = with_tiers(t)
    assert list(x.tier_min_usd) == [50000, 50000, 50000]       # Jan uses its own 80k; Feb uses Jan's 80k
    assert x.net_taker.iloc[2] == pytest.approx(-100 * (2 * 0.003 - 0.002) - 100 * 0.0004)
    assert x.net_maker.iloc[2] == pytest.approx(-100 * (0.0015 + 0.003 - 0.002) - 100 * 0.0004)
