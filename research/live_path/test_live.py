"""091: the live producers reproduce the research rules exactly (crash.py flag_series, _crash_hold.bear_sets)."""
import numpy as np
import pandas as pd

from research.live_path.producers import (bear_days, btc_fresh, crash_flags, crash_fresh, live_bars)

T0 = pd.Timestamp("2025-01-01", tz="UTC")


def _closes(seed: int = 0, n: int = 3000) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for i, p in enumerate(("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT")):
        idx = pd.date_range(T0, periods=n, freq="15min")
        c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.012, n))), index=idx)
        c.iloc[1200:1230] *= 0.9                      # a shared crash
        if i % 3 == 0:                                # gaps, as in trade-built bars
            c = c.drop(c.index[rng.choice(n, 40, replace=False)])
        out[p] = c
    return out


def test_crash_flags_equal_research_rule(monkeypatch):
    from research.kraken_crash import crash
    cl = _closes()
    monkeypatch.setattr(crash, "_close", lambda s: cl[s])
    ref = crash.flag_series(crash.DEFS["A1"])
    got = crash_flags(cl)
    assert ref.any() and got.equals(ref)


def test_bear_days_equal_research_rule(monkeypatch, tmp_path):
    import _crash_hold as ch
    n = 96 * 400
    rng = np.random.default_rng(1)
    idx = pd.date_range(T0, periods=n, freq="15min")
    c = 50000 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    pd.DataFrame({"date": idx, "open": c, "high": c * 1.001, "low": c * 0.999, "close": c,
                  "volume": 1.0}).to_feather(tmp_path / "btc.feather")
    monkeypatch.setattr(ch, "BTC", tmp_path / "btc.feather")
    monkeypatch.setattr(ch, "_BEAR", {})
    ref = ch.bear_sets()["sma200"]
    daily = pd.Series(c, index=idx).resample("1D").last()
    assert ref and bear_days(daily) == ref


def test_live_bars_drops_empty_intervals():
    df = pd.DataFrame({"close": [1.0, 1.0, 2.0], "volume": [5.0, 0.0, 3.0]})
    assert live_bars(df)["close"].tolist() == [1.0, 2.0]


def test_freshness():
    now = T0 + pd.Timedelta(hours=10)
    fresh = {f"P{i}": now - pd.Timedelta(minutes=15) for i in range(8)} | {"P8": T0, "P9": None}
    assert crash_fresh(fresh, now)[0]
    stale = {f"P{i}": now - pd.Timedelta(minutes=45) for i in range(10)}
    assert not crash_fresh(stale, now)[0]
    d = pd.Series(1.0, index=pd.date_range("2025-01-01", periods=250, freq="1D", tz="UTC"))
    last = d.index.max().date()
    assert btc_fresh(d, last + pd.Timedelta(days=2))[0]
    assert not btc_fresh(d, last + pd.Timedelta(days=3))[0]
    assert not btc_fresh(d.iloc[-150:], last)[0]


def _load_cfg(p):
    import json
    import re
    from pathlib import Path
    t = Path(p).read_text()
    t = re.sub(r'(?m)^\s*//.*$|(?<=[,{\[\s])//[^\n"]*$', "", t)
    t = re.sub(r",(\s*[}\]])", r"\1", t)
    return json.loads(t)


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        out.update(_flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
    return out


def test_proposed_config_diff():
    from pathlib import Path
    cfg = Path(__file__).resolve().parents[2] / "config"
    a = _flat(_load_cfg(cfg / "config_kraken_dryrun.json"))
    b = _flat(_load_cfg(cfg / "config_kraken_dryrun_he2s25mx.json"))
    changed = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    assert changed == {"order_types.exit", "unfilledtimeout.entry", "unfilledtimeout.exit", "api_server.listen_port"}
    assert b["order_types.exit"] == "limit" and b["order_types.stoploss"] == "market"
    assert b["order_types.emergency_exit"] == "market"
    assert b["unfilledtimeout.entry"] > 15 and b["unfilledtimeout.exit"] > 15
