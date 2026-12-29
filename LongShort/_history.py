# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
"""Longer candle history than the bot's start-up window (the short rule ranks 90 days, Bitcoin's average needs 200 days).

A backtest reads the stored candles; a dry or live run asks the exchange once, then adds each new candle as it arrives. Both
return completed candles only, indexed by opening time (UTC).
"""
from datetime import timedelta

import pandas as pd

from freqtrade.exchange import timeframe_to_seconds


def _frame(d) -> pd.DataFrame:
    return d.set_index(pd.DatetimeIndex(pd.to_datetime(d["date"], utc=True)).as_unit("ns"))[["open", "high", "low", "close", "volume"]]


def stored(strategy, pair: str, timeframe: str) -> pd.DataFrame:
    from freqtrade.data.history import load_pair_history

    c = strategy.config
    d = load_pair_history(pair=pair, timeframe=timeframe, datadir=c["datadir"], fill_up_missing=False,
                          data_format=c.get("dataformat_ohlcv", "feather"), candle_type=c["candle_type_def"])
    if d.empty:
        raise ValueError(f"{pair}: no stored {timeframe} candles in {c['datadir']}; download them first (LongShort/README.md)")
    return _frame(d)


class HistoryMixin:
    MODEL_KEY_METHODS_IGNORED = ("history",)

    def history(self, pair: str, timeframe: str, days: int, recent=None) -> pd.DataFrame:
        """completed candles of about the last `days`; `recent`: the bot's current candles, to extend the stored ones with"""
        cache = self.__dict__.setdefault("_history", {})
        k = (pair, timeframe)
        if self.dp.runmode.value not in ("dry_run", "live"):
            if k not in cache:
                cache[k] = stored(self, pair, timeframe)
            return cache[k]
        now, step = pd.Timestamp.now(tz="UTC"), pd.Timedelta(seconds=timeframe_to_seconds(timeframe))
        new = _frame(recent) if recent is not None and len(recent) else None
        old = cache.get(k)
        joined = old is not None and new is not None and new.index[0] <= old.index[-1] + step
        stale = old is not None and new is None and old.index[-1] + 2 * step <= now
        if old is None or stale or (new is not None and not joined):
            since = int((now - timedelta(days=days)).timestamp() * 1000)
            old = _frame(self.dp._exchange.get_historic_ohlcv(pair, timeframe, since, self.config["candle_type_def"]))
        if new is not None:
            old = pd.concat([old, new])
            old = old[~old.index.duplicated(keep="last")].sort_index()
        old = old[(old.index + step <= now) & (old.index >= now - timedelta(days=days + 1))]
        cache[k] = old
        return old
