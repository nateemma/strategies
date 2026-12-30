"""091: the live producers reproduce the research rules exactly (crash.py flag_series, _crash_hold.bear_sets)."""
import json

import numpy as np
import pandas as pd
import pytest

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


# ---- T005: live branches with a fake run mode (no exchange, no bot) ---------------------------------------------
class _RM:
    def __init__(self, v):
        self.value = v


class _DP:
    def __init__(self, mode, frames=None):
        self.runmode, self.frames = _RM(mode), frames or {}

    def get_pair_dataframe(self, pair, tf):
        return self.frames.get(pair)


class _Trade:
    def __init__(self, opened, pair="SOL/USD"):
        self.open_date_utc, self.pair, self.cd = opened, pair, {}

    def get_custom_data(self, k, default=None):
        return self.cd.get(k, default)

    def set_custom_data(self, k, v):
        self.cd[k] = v


def _frames(now, crash: bool):
    idx = pd.date_range(now - pd.Timedelta(hours=30), now - pd.Timedelta(minutes=15), freq="15min")
    out = {}
    for s in ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT"):
        c = np.full(len(idx), 100.0)
        if crash:
            c[-10:] = 90.0
        out[f"{s}/USD"] = pd.DataFrame({"date": idx, "close": c, "volume": 1.0})
    return out


def _hold_strategy(mode, frames):
    import _crash_hold as ch

    class Base:
        def custom_stoploss(self, *a, **k):
            return -0.05

    class S(ch.CrashHoldMixin, Base):
        CH_ON = True
        timeframe = "15m"
        config = {"stake_currency": "USD"}

    s = S()
    s.dp = _DP(mode, frames)
    return s


def test_crash_hold_live_decides_once_and_stores(monkeypatch, tmp_path):
    import _live_inputs as li
    monkeypatch.setattr(li, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(li, "STATUS", tmp_path / "status.json")
    now = pd.Timestamp("2026-12-20 12:00", tz="UTC")
    s = _hold_strategy("dry_run", _frames(now, crash=True))
    t = _Trade(now - pd.Timedelta(minutes=1))           # entry candle 11:45 -> signal bar 11:30 (flagged)
    assert s.custom_stoploss("SOL/USD", t, now, 1.0, 0.0, True) == -0.05      # at the fill: the book's backstop
    assert t.cd["ch_hold"] is True
    s.dp.frames = {}                                                         # data gone: decision must not change
    assert s.custom_stoploss("SOL/USD", t, now + pd.Timedelta(days=2), 1.0, 0.0, False) == 1.0


def test_crash_hold_live_stale_means_not_held(monkeypatch, tmp_path):
    import _live_inputs as li
    monkeypatch.setattr(li, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(li, "STATUS", tmp_path / "status.json")
    now = pd.Timestamp("2026-12-20 12:00", tz="UTC")
    s = _hold_strategy("live", _frames(now - pd.Timedelta(hours=2), crash=True))   # last bars 2 h old
    t = _Trade(now - pd.Timedelta(minutes=1))
    s.custom_stoploss("SOL/USD", t, now, 1.0, 0.0, True)
    assert t.cd["ch_hold"] is False
    assert json.loads((tmp_path / "status.json").read_text())["crash_flag"]["default_applied"] is True


def test_backtest_branch_does_not_call_live_inputs(monkeypatch):
    import _live_inputs as li
    monkeypatch.setattr(li, "crash_flag_at", lambda *a, **k: (_ for _ in ()).throw(AssertionError("live called")))
    s = _hold_strategy("backtest", {})
    s.CH_ON = False                                   # backtest path, switch off: returns the book's stop untouched
    assert s.custom_stoploss("SOL/USD", _Trade(pd.Timestamp("2026-12-20", tz="UTC")), None, 1, 0, True) == -0.05


def test_bear_size_live_stale_is_quarter(monkeypatch, tmp_path):
    import _bear_size as bs
    import _live_inputs as li
    monkeypatch.setattr(li, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(li, "STATUS", tmp_path / "status.json")
    monkeypatch.setattr(li, "BTC_DAILY", tmp_path / "missing.feather")
    monkeypatch.setattr(bs, "SIDECAR", tmp_path)

    class Base:
        def custom_stake_amount(self, *a, **k):
            return 400.0

    class S(bs.BearSizeMixin, Base):
        BS_BEAR, BS_SCALE = "sma200", 0.25

    s = S()
    s.dp = _DP("dry_run")
    out = s.custom_stake_amount("SOL/USD", pd.Timestamp("2026-12-20 12:00", tz="UTC"), 1.0, 400.0, 10.0, 1000.0,
                                1.0, "", "long")
    assert out == 100.0


def test_maker_exit_live_post_and_fallback(monkeypatch, tmp_path):
    import _mk_exit as mx
    monkeypatch.setattr(mx, "SIDECAR", tmp_path)

    class S(mx.MakerExitMixin):
        MX_ON = True

        def _mk_tick(self, pair, current_time=None):
            return 0.01

    class _Order:
        def __init__(self, t):
            self.order_date_utc = t

    s = S()
    s.dp = _DP("dry_run")
    now = pd.Timestamp("2026-12-20 12:00", tz="UTC")
    t = _Trade(now - pd.Timedelta(hours=3))
    assert abs(s.custom_exit_price("SOL/USD", t, now, 100.004, 0.03, "take_profit") - 100.02) < 1e-9
    o = _Order(now)
    kw = dict(trade=t, order=o, pair="SOL/USD", proposed_rate=100.0, current_order_rate=100.02, entry_tag="",
              side="long", is_entry=False)
    assert s.adjust_order_price(current_time=now + pd.Timedelta(minutes=14), **kw) == 100.02   # still resting
    assert s.adjust_order_price(current_time=now + pd.Timedelta(minutes=15), **kw) == 100.0    # taker fallback
    kw["current_order_rate"] = 100.0
    assert s.adjust_order_price(current_time=now + pd.Timedelta(minutes=30), **kw) == 100.0    # at the bid: left


@pytest.mark.parametrize("last_close, bear", [(50.0, True), (150.0, False)])
@pytest.mark.parametrize("age", [1, 2])
def test_todays_regime_comes_from_the_last_completed_day(monkeypatch, tmp_path, last_close, bear, age):
    """the daily file never holds today: until 2026-12-30 every live day was therefore read as NOT bear"""
    import _live_inputs as li
    monkeypatch.setattr(li, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(li, "STATUS", tmp_path / "status.json")
    monkeypatch.setattr(li, "BTC_DAILY", tmp_path / "btc.feather")
    monkeypatch.setattr(li, "_BTC", {})
    today = pd.Timestamp("2026-12-23", tz="UTC")
    t = pd.date_range(end=today - pd.Timedelta(days=age), periods=260, freq="1D")
    pd.DataFrame({"date": t, "close": [100.0] * 259 + [last_close]}).to_feather(tmp_path / "btc.feather")
    got, rec = li.bear_on(today.date(), today.date())
    assert got is bear and rec["fresh"] and not rec["default_applied"]
