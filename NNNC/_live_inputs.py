# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""091 live inputs (specs/091-kraken-live-path). Dry-run / live ONLY: backtests never call this module, so every
recorded backtest result is unchanged. The arithmetic lives in research/live_path/producers.py (tested equal to the
research rules); this module feeds it the bot's own data and applies the freshness rules:

  crash flag   from the bot's 15-minute candles of the 10 traded /USD pairs (zero-volume bars dropped); stale (fewer
               than 8 pairs with a bar in the last 30 min) -> NOT flagged (the book's normal -5 % cut)
  BTC regime   from user_data/data/kraken_live/BTC_USD-1d.feather (research/live_path/btc_daily.py, daily job);
               stale (last completed day > 2 days old, or < 201 closes) -> BEAR (quarter stake)
Every check writes user_data/data/kraken_live/status.json and logs a warning when a safe default applies.
"""
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

STRAT = Path(__file__).resolve().parents[1]
if str(STRAT) not in sys.path:
    sys.path.insert(0, str(STRAT))

LIVE_DIR = STRAT.parent / "data" / "kraken_live"
BTC_DAILY = LIVE_DIR / "BTC_USD-1d.feather"
STATUS = LIVE_DIR / "status.json"
TRADED = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT")   # = research/kraken_crash/crash.py
log = logging.getLogger(__name__)
_BTC: dict = {}


def live_mode(strategy) -> bool:
    return strategy.dp.runmode.value in ("dry_run", "live")


def _status(key: str, rec: dict) -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        doc = json.loads(STATUS.read_text()) if STATUS.is_file() else {}
    except ValueError:
        doc = {}
    doc[key] = {**rec, "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    STATUS.write_text(json.dumps(doc, indent=1, default=str) + "\n")


def crash_flag_at(strategy, sig: pd.Timestamp, now: pd.Timestamp) -> tuple[bool, dict]:
    """(flagged, record) for the signal bar sig; stale or missing data -> (False, record with default_applied)"""
    from research.live_path.producers import crash_flags, crash_fresh, live_bars   # here, so that _mk_exit.py works without research/

    closes, last = {}, {}
    quote = strategy.config.get("stake_currency", "USD")
    for s in TRADED:
        df = strategy.dp.get_pair_dataframe(f"{s}/{quote}", strategy.timeframe)
        if df is None or df.empty:
            last[s] = None
            continue
        b = live_bars(df.set_index(pd.to_datetime(df["date"], utc=True)))
        closes[s] = b["close"]
        last[s] = b.index.max() if len(b) else None
    fresh, why = crash_fresh(last, now)
    flags = crash_flags(closes) if closes else pd.Series(dtype=bool)
    known = sig in flags.index
    flagged = bool(flags.get(sig, False)) if (fresh and known) else False
    rec = {"input": "crash_flag", "signal_bar": sig.isoformat(), "fresh": fresh, "why": why,
           "bar_known": known, "flagged": flagged, "default_applied": not (fresh and known)}
    _status("crash_flag", rec)
    if rec["default_applied"]:
        log.warning("live input crash flag STALE at %s (%s; bar known %s): using NOT flagged", sig, why, known)
    return flagged, rec


def bear_on(day, today) -> tuple[bool, dict]:
    """(bear, record) for UTC day `day`; stale or missing file -> (True, record with default_applied)"""
    from research.live_path.producers import SMA_DAYS, bear_days, btc_fresh

    try:
        mtime = BTC_DAILY.stat().st_mtime
        if _BTC.get("mtime") != mtime:
            d = pd.read_feather(BTC_DAILY)
            _BTC.update(mtime=mtime, close=d.set_index(pd.to_datetime(d["date"], utc=True))["close"])
            _BTC["bear"] = bear_days(_BTC["close"])
        fresh, why = btc_fresh(_BTC["close"], today)
    except (OSError, KeyError, ValueError) as e:
        fresh, why = False, f"BTC daily file unreadable: {e}"
    if not fresh:
        bear = True
    elif day <= (c := _BTC["close"].dropna()).index[-1].date():
        bear = day in _BTC["bear"]
    else:                                 # today is never in the file: the last completed day decides
        bear = bool(c.iloc[-1] < c.iloc[-SMA_DAYS:].mean())
    rec = {"input": "btc_regime", "day": str(day), "fresh": fresh, "why": why, "bear": bear,
           "default_applied": not fresh}
    _status("btc_regime", rec)
    if not fresh:
        log.warning("live input BTC regime STALE for %s (%s): using BEAR (quarter stake)", day, why)
    return bear, rec


def signal_bar(opened) -> pd.Timestamp:
    return pd.Timestamp(opened).floor("15min") - timedelta(minutes=15)
