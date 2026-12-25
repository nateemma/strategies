"""Crowd-attention entry guard: refuse a live entry while people are talking about the coin far more than usual.

The data is the daily mention count from the AssetFeed API (https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=strategies);
the key is read from the ASSETFEED_API_KEY environment variable. It is one value per UTC day and it
arrives late: the latest day can be the day before yesterday. It is not a price and not a trading
signal, and whether this filter improves a strategy has NOT been tested.

OFF by default (`CROWD_ATTENTION_GUARD = None`): `confirm_trade_entry` is exactly the parent's.

When ON, e.g.

    class NNNC_CS_ARO_ATT(CrowdAttentionGuardMixin, NNNC_CS_ARO):
        CROWD_ATTENTION_GUARD = {}          # or {"spike_ratio": 2.0, "min_mentions": 50}

an entry is refused when the latest day that has arrived has more than `spike_ratio` (default 1.5)
times the median of the other days of the period, and at least `min_mentions` (default 20) mentions.
The period is 7 days; set ASSETFEED_DAYS to 14, 30, 90, 180 or 365 for another one (longer periods
depend on the account).

Live and dry-run only. In backtest and hyperopt the guard does nothing: the value known today must
not be applied to past candles. It also lets the entry through when there is no answer to give
(no key, request failed, unknown coin, fewer than 4 earlier days, latest day older than 3 days).

To see what the guard would say now, without freqtrade:

    python utils/CrowdAttentionGuardMixin.py BTC SOL XRP
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from statistics import median

logger = logging.getLogger(__name__)

API_URL = "https://api.assetfeed.com/api/v2/"
CACHE_SECONDS = 24 * 3600  # the data is daily
RETRY_SECONDS = 3600
MAX_AGE_DAYS = 3  # a latest day older than this gives no answer
ALLOWED_DAYS = (7, 14, 30, 90, 180, 365)  # 3 days are too few to compare


def read_days(raw: str | None) -> int:
    """The ASSETFEED_DAYS setting. Empty means 7."""
    text = (raw or "").strip()
    if not text:
        return 7
    if text.isdigit() and int(text) in ALLOWED_DAYS:
        return int(text)
    raise ValueError(f"ASSETFEED_DAYS must be one of {', '.join(map(str, ALLOWED_DAYS))}")


def explain(error: Exception) -> str:
    """Say why the key was turned down, from the status and the error code."""
    if not isinstance(error, urllib.error.HTTPError) or error.code not in (401, 403, 429):
        return str(error)
    try:
        detail = json.load(error)["error"]
        code = detail["code"] if isinstance(detail, dict) else detail
    except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException):
        code = None  # no readable body: go by the status
    if error.code == 401 or code == "too_many_invalid_keys":
        reason = "AssetFeed did not accept the key (ASSETFEED_API_KEY)"
    elif code == "rate_limited":
        reason = "too many AssetFeed requests at once, wait a minute"
    elif error.code == 429:
        reason = "this AssetFeed key has no requests left for now"
    elif code == "tier_restricted":
        reason = "this key cannot load that many days, set ASSETFEED_DAYS to 7"
    else:
        reason = "AssetFeed did not allow this account to load data"
    return f"{reason} (HTTP {error.code})"


def _get(path: str, params: dict, key: str) -> dict:
    request = urllib.request.Request(
        f"{API_URL}{path}?{urllib.parse.urlencode(params)}",
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)["data"]


def attention(series: list, today: date, spike_ratio: float = 1.5, min_mentions: int = 20) -> dict | None:
    """Judge the latest day that arrived against the median of the others; None = not enough data."""
    days = sorted(
        (date.fromisoformat(p["date"]), p["value"]) for p in series if p.get("value") is not None
    )
    days = [(d, v) for d, v in days if d < today]  # today is not a full day
    if len(days) < 5 or (today - days[-1][0]).days > MAX_AGE_DAYS:
        return None
    day, mentions = days[-1]
    usual = median(v for _, v in days[:-1])
    return {
        "day": day.isoformat(),
        "mentions": mentions,
        "usual": usual,
        "spike": mentions >= min_mentions and mentions > spike_ratio * usual,
    }


class CrowdAttentionGuardMixin:
    CROWD_ATTENTION_GUARD: dict | None = None
    # a live-only entry veto; it does not shape the weights
    MODEL_KEY_IGNORED = ("CROWD_ATTENTION_GUARD",)
    MODEL_KEY_METHODS_IGNORED = ("confirm_trade_entry",)

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time,
                            entry_tag, side, **kwargs) -> bool:
        ok = super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time,
                                         entry_tag, side, **kwargs)
        if not ok or self.CROWD_ATTENTION_GUARD is None:
            return ok
        if self.dp.runmode.value not in ("live", "dry_run"):
            return ok
        state = self.crowd_attention(pair.split("/")[0])
        if state is None or not state["spike"]:
            return ok
        logger.info(
            "%s: entry refused, crowd attention spike on %s (%s mentions, usual %s)",
            pair, state["day"], state["mentions"], state["usual"],
        )
        return False

    def crowd_attention(self, symbol: str) -> dict | None:
        """`attention()` for one coin, cached; None when there is no answer (the entry then passes)."""
        cache = self.__dict__.setdefault("_crowd_cache", {})
        cached = cache.get(symbol)
        if cached and time.monotonic() < cached[0]:
            today = datetime.now(timezone.utc).date()
            if not cached[1] or (today - date.fromisoformat(cached[1]["day"])).days <= MAX_AGE_DAYS:
                return cached[1]
        state, ttl = None, RETRY_SECONDS
        key = os.environ.get("ASSETFEED_API_KEY")
        if not key:
            logger.warning("crowd attention guard: ASSETFEED_API_KEY is not set, entries are not filtered")
        else:
            try:
                days = read_days(os.environ.get("ASSETFEED_DAYS"))
                coins = self.__dict__.setdefault("_crowd_coins", {})  # symbol -> symbol as listed
                if symbol not in coins:
                    coin = _get("get_crypto_details", {"identifier": symbol}, key)
                    if coin["symbol"].upper() != symbol.upper():
                        raise ValueError(f"asked for {symbol}, got {coin['symbol']}")
                    coins[symbol] = coin["symbol"]
                data = _get(
                    "get_chart_data",
                    {"class": "crypto", "identifier": coins[symbol], "kind": "mentions", "days": days},
                    key,
                )
                state = attention(data["series"], datetime.now(timezone.utc).date(),
                                  **(self.CROWD_ATTENTION_GUARD or {}))
                ttl = CACHE_SECONDS
            except Exception as error:  # noqa: BLE001 -- an optional filter must not stop the bot
                logger.warning("crowd attention guard: no data for %s: %s", symbol, explain(error))
        cache[symbol] = (time.monotonic() + ttl, state)
        return state


def main(symbols: list) -> int:
    logging.basicConfig(format="%(message)s")
    if not symbols or not os.environ.get("ASSETFEED_API_KEY"):
        print("usage: ASSETFEED_API_KEY=... python utils/CrowdAttentionGuardMixin.py BTC [SOL ...]")
        return 2
    guard = CrowdAttentionGuardMixin()
    guard.CROWD_ATTENTION_GUARD = {}
    for symbol in symbols:
        state = guard.crowd_attention(symbol.split("/")[0].upper())
        if state is None:
            print(f"{symbol}: no answer (entries would pass)")
        else:
            verdict = "SPIKE (entries would be refused)" if state["spike"] else "no spike"
            print(f"{symbol}: {state['day']} {state['mentions']} mentions, usual {state['usual']}: {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
