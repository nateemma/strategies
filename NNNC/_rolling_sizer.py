# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Stake WITH recent volatility (research/rules_sandbox/nnnc_first_uses.json round_5; sandbox rule `rolling_sizer`).

stake x clip(rolling vol / median, 0.5, 1.5) / norm, where rolling vol is the root mean squared log return over the last
96 bars with volume up to the signal candle (a return across a gap over 24 h counts 0), and median / norm come from the
book's validation-tail entries (research/rules_sandbox/rolling_refs.json, keyed by the end of MODEL_TRAIN_TIMERANGE), so
the expected stake is unchanged. Applied to the proposed stake before the width sizer's weight and the fillable cap.
Fewer than 97 bars with volume in the analysed frame (the first ~2 days after a 64-candle startup): factor 1.
Post-model and stake-only. Not in utils/EntryFramework.py: that waits for a pass and the user's decision.
"""

import json
from datetime import timedelta
from pathlib import Path

import numpy as np

REFS = Path(__file__).resolve().parents[1] / "research" / "rules_sandbox" / "rolling_refs.json"
N = 96
GAP = np.timedelta64(24, "h")


def rolling_vol(close: np.ndarray, volume: np.ndarray, dates: np.ndarray, with_return: bool = False):
    """The sandbox's measure at the last bar given (garch_pole.rolling_series); NaN with fewer than N + 1 bars with volume.
    with_return: also the log return over the same N returns (garch_pole's ret96)."""
    keep = np.flatnonzero((volume > 0) & (close > 0))[-(N + 1):]
    if len(keep) < N + 1:
        return (float("nan"), float("nan")) if with_return else float("nan")
    lc = np.log(close[keep])
    r = np.diff(lc)
    r[np.diff(dates[keep]) > GAP] = 0.0
    v = float(np.sqrt(np.mean(r * r)))
    return (v, float(lc[-1] - lc[0])) if with_return else v


class RollingVolSizerMixin:
    RV_CLIP = (0.5, 1.5)
    #: round 6 "down": no up-weight when the pair's return over the same bars is < 0; round 7 "breadth": no up-weight
    #: when more than half of the whitelist pairs with a value (at least BREADTH_MIN_PAIRS) have a negative return;
    #: round 8 "recovery": breadth, released while that share is below its value 24 h earlier; round 9 "recovery72":
    #: released only while below its values 24 h AND 72 h earlier; "recovery_btc": the 24 h release only while BTC's
    #: close is at or above its 768-bar EMA (full BTC history read from the data file: backtest-exact, not live-ready)
    RV_GUARD = None
    #: round 10: x RV_DERISK where the breadth guard is on (RV_GUARD "breadth"); with RV_VOL False, that factor alone
    #: (no rolling vol), / norm_derisk<d>
    RV_DERISK = None
    RV_VOL = True
    BREADTH_MIN_PAIRS = 6
    MODEL_KEY_IGNORED = ("RV_CLIP", "RV_GUARD", "RV_DERISK", "RV_VOL", "BREADTH_MIN_PAIRS")
    MODEL_KEY_METHODS_IGNORED = ("rv_factor", "_rv_ref", "_rv_norm_key", "_rv_breadth_on", "_rv_at", "_rv_share", "_rv_below", "_rv_btctrend")

    def _rv_ref(self) -> dict:
        cache = self.__dict__.get("_rv_ref_cache")
        if cache is None:
            key = str(getattr(self, "MODEL_TRAIN_TIMERANGE", "")).split("-")[-1]
            refs = json.loads(REFS.read_text())
            if key not in refs:
                raise KeyError(f"{type(self).__name__}: no rolling reference for cutoff {key!r} in {REFS}")
            cache = self.__dict__["_rv_ref_cache"] = refs[key]
        return cache

    def _rv_norm_key(self) -> str:
        """research/rules_sandbox/garch_pole.norm_key."""
        if self.RV_DERISK is not None:
            return f"norm_breadth_derisk{float(self.RV_DERISK)}" if self.RV_VOL else f"norm_derisk{float(self.RV_DERISK)}"
        base = "norm" if self.RV_GUARD is None else f"norm_{self.RV_GUARD}"
        lo, hi = self.RV_CLIP
        return base if (lo, hi) == (0.5, 1.5) else f"{base}_clip{lo}-{hi}"

    def _rv_at(self, pair: str, signal) -> tuple:
        """(rolling vol, its 96-bar return) at the pair's last bar with volume at or before the signal candle."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return float("nan"), float("nan")
        df = df[df["date"] <= signal]
        if df.empty:
            return float("nan"), float("nan")
        return rolling_vol(df["close"].to_numpy(float), df["volume"].to_numpy(float),
                           df["date"].dt.tz_localize(None).to_numpy("datetime64[ns]"), with_return=True)

    def _rv_share(self, signal) -> float:
        """Share of whitelist pairs with a negative ret96 at `signal`; NaN under BREADTH_MIN_PAIRS with a value."""
        rets = [self._rv_at(p, signal)[1] for p in self.dp.current_whitelist()]
        rets = [r for r in rets if np.isfinite(r)]
        return sum(r < 0 for r in rets) / len(rets) if len(rets) >= self.BREADTH_MIN_PAIRS else float("nan")

    def _rv_below(self, share: float, signal, hours: int) -> bool:
        prev = self._rv_share(signal - timedelta(hours=hours))
        return bool(np.isfinite(prev) and share < prev)

    def _rv_btctrend(self, signal) -> float:
        """utils/RegimeState.btctrend on the full BTC/USDT 15m file, at the last BTC bar at or before `signal`."""
        s = self.__dict__.get("_rv_btc_cache")
        if s is None:
            import pandas as pd
            from research.clfstudy.data import load_pair
            from utils import RegimeState as RS

            btc = load_pair("BTC/USDT")
            s = RS.btctrend(btc)
            s.index = pd.to_datetime(btc["date"], utc=True)
            s = self.__dict__["_rv_btc_cache"] = s
        i = s.index.searchsorted(signal, side="right") - 1
        return float(s.iloc[i]) if i >= 0 else float("nan")

    def _rv_breadth_on(self, signal) -> bool:
        return self._rv_share(signal) > 0.5

    def rv_factor(self, pair: str, current_time) -> float:
        from freqtrade.exchange import timeframe_to_minutes

        signal = current_time - timedelta(minutes=timeframe_to_minutes(self.timeframe))
        if not self.RV_VOL:
            d = float(self.RV_DERISK)
            return (d if self._rv_breadth_on(signal) else 1.0) / self._rv_ref()[self._rv_norm_key()]
        v, ret = self._rv_at(pair, signal)
        if not (np.isfinite(v) and v > 0):
            return 1.0
        ref = self._rv_ref()
        f = float(np.clip(v / ref["median"], *self.RV_CLIP))
        if self.RV_GUARD == "down":
            f = min(f, 1.0) if ret < 0 else f
        elif self.RV_GUARD == "breadth":
            if self._rv_breadth_on(signal):
                f = min(f, 1.0) * (1.0 if self.RV_DERISK is None else float(self.RV_DERISK))
        elif self.RV_GUARD == "recovery":
            share, prev = self._rv_share(signal), self._rv_share(signal - timedelta(hours=24))
            f = min(f, 1.0) if share > 0.5 and not (np.isfinite(prev) and share < prev) else f
        elif self.RV_GUARD in ("recovery72", "recovery_btc"):
            share = self._rv_share(signal)
            if share > 0.5:
                if self.RV_GUARD == "recovery72":
                    release = self._rv_below(share, signal, 24) and self._rv_below(share, signal, 72)
                else:
                    release = self._rv_below(share, signal, 24) and self._rv_btctrend(signal) >= 0
                f = f if release else min(f, 1.0)
        elif self.RV_GUARD is not None:
            raise ValueError(f"{type(self).__name__}: RV_GUARD {self.RV_GUARD!r}")
        return f / ref[self._rv_norm_key()]

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        if self.dp.runmode.value in ("plot", "other"):
            return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake, min_stake,
                                               max_stake, leverage, entry_tag, side, **kwargs)
        return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake * self.rv_factor(pair, current_time),
                                           min_stake, max_stake, leverage, entry_tag, side, **kwargs)
