# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""research/bear2022 fixes (user request 2026-11-05; research/bear2022/fixes_preregistration.json). All post-model:
the model key is the base's, so every arm reuses mt2b's (or Y22B's) weights.

research/bear2022/miss.json: in 2022 mt2b still ranks the label's setups (AUC 0.90) but its p(trade) shifts up, so the
fixed 0.80 threshold fires on 11% of bars (4.8% walk-forward), and its off-setup entries lose more, many at the -15%
grace-window stop.

  RateCapMixin     (fix 1) entry also needs p(trade) >= the (1 - r) quantile of the pair's own p(trade) over the
                   previous RC_WINDOW bars (min RC_MIN_PERIODS, else no cap); r = the model's validation-tail rate at
                   its threshold (research/bear2022/fix_rates.json, keyed by MODEL_TRAIN_TIMERANGE; seed N != 1 reads
                   "rates_sN", that seed's own model) times RC_RATE_SCALE (1.0; 0.5 in the fixes2 half-rate arm).
                   Only tightens.
  BtcBearGateMixin (fix 2) no entry while BTC/USDT's close < its EMA(BG_SPAN) (30 days), from the long history
                   store (utils/CloseHistoryStore; local data + the bot's candles), so the EMA is warm on day one.
                   Unavailable history -> no veto.
  HighVolStopMixin (fix 3) a trade whose signal candle's ATR14 / close exceeds the HV_Q quantile of the pair's own
                   previous HV_WINDOW bars (history store) holds HV_GRACE_LEVEL (-7.5%) instead of the -15% grace
                   stop through the grace window; everything after the window unchanged.
  BtcCrashGateMixin (fixes2) utils/BtcRegimeGate.py's "crash" mode at its defaults: no entry while BTC/USDT's
                   close < EMA(close, 50) AND log(close / close 96 bars ago) < -0.05, from the same history store.
                   Unavailable history -> no veto.
  SeedEnsembleMixin (fixes_e12) every head's probabilities averaged over the models of ENS_SEEDS (the class's own
                   seed plus the others, each found by the same model key at that seed; missing -> ModelMissing),
                   then NNMT2's own threshold on the averaged p(trade). Post-model.
  RankCapMixin     (fixes_xr, option 3) entry also needs fewer than XR_K other pairs with a higher p(trade) on the
                   same bar (cross-sectional rank among the whitelist's scored pairs; ties keep). Every pair is scored
                   in advise_indicators -- freqtrade's backtest runs it for all pairs (advise_all_indicators) before
                   any entry -- and the rank is taken at entry. BACKTEST-ONLY as written: live, the other pairs'
                   scores would be a candle old. Only tightens.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
RATES = Path(__file__).resolve().parents[1] / "research" / "bear2022" / "fix_rates.json"
BTC = "BTC/USDT"


def rolling_cap(p: np.ndarray, rate: float, window: int, min_periods: int) -> np.ndarray:
    """(1 - rate) quantile of p over the previous `window` values (NaN until min_periods)."""
    return pd.Series(p).rolling(window, min_periods=min_periods).quantile(1.0 - rate).shift(1).to_numpy()


def bear_state(close: pd.Series, span: int) -> np.ndarray:
    """True where close < its EMA(span) (adjust=False, NaN until span bars)."""
    ema = close.ewm(span=span, adjust=False, min_periods=span).mean()
    return (close < ema).to_numpy() & ema.notna().to_numpy()


def crash_state(close: pd.Series, ema_len: int, lookback: int, drop: float) -> np.ndarray:
    """BtcRegimeGate's crash rule: close < talib EMA(ema_len) and log-return over `lookback` bars < -drop."""
    import talib

    c = close.astype(float).reset_index(drop=True)
    ema = pd.Series(talib.EMA(c.to_numpy(), ema_len))
    ret = np.log(c) - np.log(c.shift(lookback))
    return ((c < ema) & (ret < -drop)).fillna(False).to_numpy(bool)


def high_vol(df: pd.DataFrame, window: int, q: float, min_periods: int) -> np.ndarray:
    """True where ATR14 / close exceeds the q quantile of its own previous `window` bars."""
    from Framework.TrainingSignals import _atr

    r = pd.Series(_atr(df) / np.maximum(df["close"].to_numpy(float), 1e-12))
    ref = r.rolling(window, min_periods=min_periods).quantile(q).shift(1)
    return (r > ref).to_numpy() & ref.notna().to_numpy()


class _StoreMixin:
    MODEL_KEY_METHODS_IGNORED = ("_bf_store",)

    def _bf_store(self):
        store = self.__dict__.get("_bf_store_obj")
        if store is None:
            from utils.CloseHistoryStore import CloseHistoryStore

            mode = str(getattr(self.config.get("runmode", ""), "value", self.config.get("runmode", "")))
            live = mode in ("live", "dry_run")
            persist = Path(self.config["user_data_dir"]) / "data" / "bear_fix_history" / type(self).__name__ if live else None
            store = self.__dict__["_bf_store_obj"] = CloseHistoryStore(
                self.config["datadir"], self.timeframe, self.config.get("dataformat_ohlcv", "feather"),
                persist_dir=persist, keep_bars=20000 if live else None)
        return store


class RateCapMixin:
    RC_WINDOW = 2880  # 30 days of 15m bars
    RC_MIN_PERIODS = 672  # 7 days
    RC_RATE_SCALE = 1.0
    RC_RATES_KEY = None  # fix_rates.json section; None -> "rates" (seed 1) / "rates_sN"
    MODEL_KEY_IGNORED = ("RC_WINDOW", "RC_MIN_PERIODS", "RC_RATE_SCALE", "RC_RATES_KEY")
    MODEL_KEY_METHODS_IGNORED = ("process_predictions", "_rc_rate")

    def _rc_rate(self) -> float:
        seed = int(getattr(self, "MODEL_SEED", 1) or 1)
        rates = json.loads(RATES.read_text()).get(self.RC_RATES_KEY or ("rates" if seed == 1 else f"rates_s{seed}"), {})
        key = getattr(self, "MODEL_TRAIN_TIMERANGE", None)
        if key not in rates:
            raise KeyError(f"{type(self).__name__}: no fix-1 rate for MODEL_TRAIN_TIMERANGE {key!r} seed {seed} in {RATES}")
        return float(rates[key]["rate"]) * float(self.RC_RATE_SCALE)

    def process_predictions(self, dataframe, predictions):
        dataframe = super().process_predictions(dataframe, predictions)
        p = np.asarray(self._head_probs["trading"])[:, 1]
        n = len(dataframe)
        p = np.r_[np.full(n - len(p), np.nan), p] if len(p) < n else p[-n:]
        cap = rolling_cap(p, self._rc_rate(), self.RC_WINDOW, self.RC_MIN_PERIODS)
        veto = np.isfinite(cap) & ~(p >= cap) & (dataframe["predict_buy"].to_numpy() > 0)
        before = int((dataframe["predict_buy"] > 0).sum())
        dataframe.loc[veto, "predict_buy"] = 0
        print(f"    rate cap {self.curr_pair}: vetoed {int(veto.sum())} of {before} buy bars")
        return dataframe


class BtcBearGateMixin(_StoreMixin):
    BG_SPAN = 2880  # 30 days of 15m bars
    MODEL_KEY_IGNORED = ("BG_SPAN",)
    MODEL_KEY_METHODS_IGNORED = ("process_predictions", "_bg_bear", "informative_pairs")

    def informative_pairs(self):
        pairs = list(super().informative_pairs())
        if (BTC, self.timeframe) not in pairs:
            pairs.append((BTC, self.timeframe))
        return pairs

    def _bg_bear(self, dates: pd.Series) -> np.ndarray:
        store = self._bf_store()
        btc = self.dp.get_pair_dataframe(BTC, self.timeframe) if self.dp else None
        if btc is not None and len(btc):
            store.update(BTC, btc)
        h = store.series(BTC, pd.Timestamp(dates.iloc[0]))
        if h is None:
            log.warning("%s: BTC history unavailable; bear gate open", type(self).__name__)
            return np.zeros(len(dates), dtype=bool)
        bear = pd.Series(bear_state(h["close"].astype(float).reset_index(drop=True), self.BG_SPAN),
                         index=pd.to_datetime(h["date"], utc=True))
        return bear.reindex(pd.to_datetime(dates, utc=True)).fillna(False).to_numpy(bool)

    def process_predictions(self, dataframe, predictions):
        dataframe = super().process_predictions(dataframe, predictions)
        veto = self._bg_bear(dataframe["date"]) & (dataframe["predict_buy"].to_numpy() > 0)
        before = int((dataframe["predict_buy"] > 0).sum())
        dataframe.loc[veto, "predict_buy"] = 0
        print(f"    bear gate {self.curr_pair}: vetoed {int(veto.sum())} of {before} buy bars")
        return dataframe


class BtcCrashGateMixin(_StoreMixin):
    CG_EMA_LEN = 50  # BtcRegimeGate.btc_gate_ema_len
    CG_LOOKBACK = 96  # btc_crash_lookback (24 h)
    CG_DROP = 0.05  # btc_crash_drop
    MODEL_KEY_IGNORED = ("CG_EMA_LEN", "CG_LOOKBACK", "CG_DROP")
    MODEL_KEY_METHODS_IGNORED = ("process_predictions", "_cg_crash", "informative_pairs")

    def informative_pairs(self):
        pairs = list(super().informative_pairs())
        if (BTC, self.timeframe) not in pairs:
            pairs.append((BTC, self.timeframe))
        return pairs

    def _cg_crash(self, dates: pd.Series) -> np.ndarray:
        store = self._bf_store()
        btc = self.dp.get_pair_dataframe(BTC, self.timeframe) if self.dp else None
        if btc is not None and len(btc):
            store.update(BTC, btc)
        h = store.series(BTC, pd.Timestamp(dates.iloc[0]))
        if h is None:
            log.warning("%s: BTC history unavailable; crash gate open", type(self).__name__)
            return np.zeros(len(dates), dtype=bool)
        crash = pd.Series(crash_state(h["close"], self.CG_EMA_LEN, self.CG_LOOKBACK, self.CG_DROP),
                          index=pd.to_datetime(h["date"], utc=True))
        return crash.reindex(pd.to_datetime(dates, utc=True)).fillna(False).to_numpy(bool)

    def process_predictions(self, dataframe, predictions):
        dataframe = super().process_predictions(dataframe, predictions)
        veto = self._cg_crash(dataframe["date"]) & (dataframe["predict_buy"].to_numpy() > 0)
        before = int((dataframe["predict_buy"] > 0).sum())
        dataframe.loc[veto, "predict_buy"] = 0
        print(f"    crash gate {self.curr_pair}: vetoed {int(veto.sum())} of {before} buy bars")
        return dataframe


class _MeanClassifier:
    """predict() = the members' per-head probabilities averaged."""

    def __init__(self, members):
        self.members = members

    def predict(self, data):
        preds = [m.predict(data) for m in self.members]
        return {h: np.mean([np.asarray(p[h]) for p in preds], axis=0) for h in preds[0]}


class SeedEnsembleMixin:
    ENS_SEEDS = (1, 2)
    MODEL_KEY_IGNORED = ("ENS_SEEDS",)
    MODEL_KEY_METHODS_IGNORED = ("get_predictions", "_ens_members")

    def _ens_members(self, classifier) -> list:
        members = self.__dict__.get("_ens_clfs")
        if members is not None:
            return members
        from Framework import ModelKey as MK

        own = int(getattr(self, "MODEL_SEED", 1) or 1)
        if own not in self.ENS_SEEDS:
            raise ValueError(f"{type(self).__name__}: MODEL_SEED {own} not in ENS_SEEDS {self.ENS_SEEDS}")
        members, paths = [classifier], [classifier.model_path]
        for s in self.ENS_SEEDS:
            if s == own:
                continue
            k = type(f"{type(self).__name__}_ens{s}", (type(self),), {"MODEL_SEED": s, "__module__": type(self).__module__})
            loc = MK.locate_for(k, self.config, k.__name__, storage=self.get_storage_location())
            if loc.kind in ("absent", "mainline-absent"):
                raise MK.ModelMissing(f"{type(self).__name__}: no seed-{s} weights ({loc.prefix}__{loc.hash})")
            MK.check_manifest(loc)
            clf = self.get_classifier(self.classifier_type, self.curr_pair, self.seq_len, classifier.num_features)
            clf.set_model_path(loc.path)
            clf.set_batch_size(self.batch_size)
            members.append(clf)
            paths.append(clf.model_path)
        print(f"    seed ensemble {type(self).__name__}: seeds {self.ENS_SEEDS} -> {paths}")
        self.__dict__["_ens_clfs"] = members
        return members

    def get_predictions(self, dataframe, classifier):
        if classifier is None:
            return super().get_predictions(dataframe, classifier)
        return super().get_predictions(dataframe, _MeanClassifier(self._ens_members(classifier)))


class RankCapMixin:
    XR_K = 2
    MODEL_KEY_IGNORED = ("XR_K",)
    MODEL_KEY_METHODS_IGNORED = ("advise_indicators", "process_predictions", "_xr_p")

    def _xr_p(self, n: int) -> np.ndarray:
        p = np.asarray(self._head_probs["trading"])[:, 1]
        return np.r_[np.full(n - len(p), np.nan), p] if len(p) < n else p[-n:]

    def advise_indicators(self, dataframe, metadata):  # freqtrade's wrapper of populate_indicators (not key-hashed)
        dataframe = super().advise_indicators(dataframe, metadata)
        self.get_predictions(dataframe, self.classifier)
        self.__dict__.setdefault("_xr_scores", {})[metadata["pair"]] = pd.Series(
            self._xr_p(len(dataframe)), index=pd.DatetimeIndex(dataframe["date"]))
        return dataframe

    def process_predictions(self, dataframe, predictions):
        dataframe = super().process_predictions(dataframe, predictions)
        scores = self.__dict__.get("_xr_scores", {})
        dates = pd.DatetimeIndex(dataframe["date"])
        p = self._xr_p(len(dataframe))
        own = scores.get(self.curr_pair)
        same = own is not None and np.allclose(own.reindex(dates).to_numpy(float), p, equal_nan=True)
        others = [s.reindex(dates).to_numpy(float) for k, s in scores.items() if k != self.curr_pair]
        higher = (np.column_stack(others) > p[:, None]).sum(axis=1) if others else np.zeros(len(p), dtype=int)
        buy = dataframe["predict_buy"].to_numpy() > 0
        veto = buy & (higher >= self.XR_K)
        dataframe.loc[veto, "predict_buy"] = 0
        print(f"    rank cap {self.curr_pair}: vetoed {int(veto.sum())} of {int(buy.sum())} buy bars "
              f"(K {self.XR_K}, {len(scores)} pairs scored, own scores reproduced {same})")
        return dataframe


class HighVolStopMixin(_StoreMixin):
    HV_WINDOW = 2880  # 30 days
    HV_MIN_PERIODS = 672
    HV_Q = 0.90
    HV_GRACE_LEVEL = -0.075  # half the -15% grace stop
    MODEL_KEY_IGNORED = ("HV_WINDOW", "HV_MIN_PERIODS", "HV_Q", "HV_GRACE_LEVEL")
    MODEL_KEY_METHODS_IGNORED = ("custom_stoploss", "_hv_flag")

    def _hv_flag(self, pair: str, signal_date: pd.Timestamp) -> bool:
        cache = self.__dict__.setdefault("_hv_cache", {})
        store = self._bf_store()
        h = store.series(pair, signal_date)
        if h is None:
            return False
        key = (pair, len(h), h["date"].iloc[-1])
        s = cache.get(key)
        if s is None:
            s = pd.Series(high_vol(h.reset_index(drop=True), self.HV_WINDOW, self.HV_Q, self.HV_MIN_PERIODS),
                          index=pd.to_datetime(h["date"], utc=True))
            cache.clear()
            cache[key] = s
        return bool(s.get(pd.Timestamp(signal_date), False))

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        r = super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)
        _gh = getattr(self, "stoploss_grace_hours", 0.0)
        grace_hours = float(getattr(_gh, "value", _gh) or 0.0)
        if not after_fill or grace_hours <= 0.0:
            return r
        age_h = (current_time - self.trade_clock_start(trade)).total_seconds() / 3600.0
        if age_h >= grace_hours:
            return r
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is not None and len(df):
            self._bf_store().update(pair, df)
        tf = pd.Timedelta(self.timeframe)
        signal = pd.Timestamp(trade.open_date_utc).floor(tf) - tf  # the candle whose close made the signal
        if self._hv_flag(pair, signal):
            return max(r, self.HV_GRACE_LEVEL)
        return r
