# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_LongShort_Calm: NNNC_LongShort whose short side skips the most volatile coins (studies 128 and 129). Everything else is the same,
and so is the model: one trained for NNNC_LongShort is used as it is.

  volatility   standard deviation of a coin's last seven daily returns, at 00:00 UTC
  the line     set at the start of each month: the top SHORT_SKIP share of all short coins' values over the year before
  the rule     no new short that day on a coin above the line, or without a reading. Open shorts are left alone.

RESULTS ARE PROVISIONAL, as for NNNC_LongShort.
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

from _short_side import BAR  # noqa: E402
from NNNC_LongShort import NNNC_LongShort  # noqa: E402

log = logging.getLogger(__name__)
DAY = pd.Timedelta("1D")


def calm_days(closes: pd.DataFrame, skip: float) -> pd.DataFrame:
    """by UTC day and coin: may a short open that day. `closes`: daily closes by opening time; a day uses only closes before it"""
    c = closes.reindex(pd.date_range(closes.index[0], closes.index[-1], freq=DAY))
    v = np.log(c).diff().rolling(7, min_periods=5).std()
    v.index = v.index + DAY
    out = pd.DataFrame(False, v.index, v.columns)
    for a in v.index.normalize().map(lambda t: t.replace(day=1)).unique():
        back = v[(v.index >= a - 365 * DAY) & (v.index < a)].to_numpy()
        if np.isfinite(back).any():
            now = (v.index >= a) & (v.index < a + pd.offsets.MonthBegin(1))
            out[now] = v[now] <= np.nanquantile(back, 1 - skip)
    return out


class NNNC_LongShort_Calm(NNNC_LongShort):
    SHORT_SKIP = 0.2
    MODEL_KEY_IGNORED = ("SHORT_SKIP",)
    MODEL_KEY_METHODS_IGNORED = ("populate_entry_trend", "_calm")

    def _calm(self, pair: str, dates: pd.Series) -> np.ndarray:
        """per candle: is the coin calm on the day its close falls in"""
        days = (pd.DatetimeIndex(dates) + BAR).floor("1D").as_unit("ns")
        t = self.__dict__.get("_calm_table")
        if t is None or (self._running() and days[-1] not in t.index):
            try:
                t = calm_days(pd.DataFrame({p: self.history(p, "1d", 410)["close"] for p in self._lists()[1]}), self.SHORT_SKIP)
                self._calm_table = t
            except Exception as e:  # noqa: BLE001 -- a failed download must not stop the bot
                if not self._running():
                    raise
                log.warning("daily candles of the short coins are missing (%s); no new shorts", e)
                return np.zeros(len(days), bool)
        return t[pair].reindex(days, fill_value=False).to_numpy(bool)

    def populate_entry_trend(self, dataframe, metadata):
        dataframe = super().populate_entry_trend(dataframe, metadata)
        if metadata["pair"] in self._lists()[1]:
            dataframe["enter_short"] = np.where(self._calm(metadata["pair"], dataframe["date"]), dataframe["enter_short"], 0)
        return dataframe
