"""091 live producers (specs/091-kraken-live-path): the crash flag and the BTC 200-day regime as pure functions, so the
dry-run / live bot and the parity checks share one implementation. Backtests do NOT use this module; they keep reading
the committed research files (research/kraken_crash/flags_A1.json, the BTC feather), so no recorded result changes.

  crash_flags  same arithmetic as research/kraken_crash/crash.py flag_series (A1): per pair, the 16-row return on
               that pair's own series; flagged when >= 5 pairs are down >= 5 %; held for 8 rows (the row and the 7
               before) on the union of bar times
  bear_days    same rule as NNNC/_crash_hold.bear_sets()["sma200"]: day D is BEAR when the daily close of D-1 is below
               the 200-day simple average of daily closes up to D-1
  live_bars    the live candle feed returns a zero-volume bar for an empty interval; the research bars have no row
               there, so those bars are dropped before the 16-row return
Freshness checks return (fresh, reason); a caller that gets fresh=False must use the stated safe default
(crash: not flagged; regime: bear) and say so in its log and status file.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

LOOKBACK, COOL = 16, 8
DROP, MIN_PAIRS = -0.05, 5
SMA_DAYS = 200
MIN_FRESH_PAIRS, FRESH_MIN = 8, 30
BTC_MAX_AGE_DAYS = 2


def live_bars(df: pd.DataFrame) -> pd.DataFrame:
    """drop the zero-volume bars the live feed returns for empty intervals"""
    return df[df["volume"] > 0]


def crash_flags(closes: dict[str, pd.Series]) -> pd.Series:
    """bool flag per bar time (UTC) from each pair's 15-minute closes"""
    r = pd.concat({p: c.pct_change(LOOKBACK) for p, c in closes.items()}, axis=1, sort=True)   # pinned: pandas will stop sorting by default
    raw = (r <= DROP).sum(axis=1) >= MIN_PAIRS
    return raw.astype(int).rolling(COOL, min_periods=1).max().astype(bool)


def bear_days(daily_close: pd.Series) -> set[date]:
    """BEAR UTC dates from completed daily closes indexed by UTC day"""
    c = daily_close.dropna().sort_index()
    prev_bear = (c < c.rolling(SMA_DAYS).mean()).shift(1, fill_value=False)
    return {t.date() for t, b in prev_bear.items() if b}


def crash_fresh(last_bar: dict[str, pd.Timestamp], now: pd.Timestamp) -> tuple[bool, str]:
    """fresh when at least 8 of the pairs have a bar that opened within the last 30 minutes"""
    n = sum((now - t) <= pd.Timedelta(minutes=FRESH_MIN) for t in last_bar.values() if t is not None)
    return n >= MIN_FRESH_PAIRS, f"{n}/{len(last_bar)} pairs with a bar in the last {FRESH_MIN} min"


def btc_fresh(daily_close: pd.Series, today: date) -> tuple[bool, str]:
    """fresh when the last completed day is at most 2 days old and there are >= 201 closes"""
    c = daily_close.dropna()
    if c.empty:
        return False, "no BTC daily closes"
    last = c.index.max().date()
    ok = (today - last) <= timedelta(days=BTC_MAX_AGE_DAYS) and len(c) >= SMA_DAYS + 1
    return ok, f"last day {last}, {len(c)} closes"
