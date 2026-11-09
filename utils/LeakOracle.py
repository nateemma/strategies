"""Leak oracle (feature 043): a deliberately LOOKAHEAD entry confirmation, perfect or degraded, that
measures how much skill a forecaster would need to replace a leaked signal. Never promotable.

A strategy registers its leaked value at import time with `register_leaked_signal(name, value_fn,
horizon)`. `value_fn(strategy, dataframe)` returns the CONTINUOUS future value (NaN where the future
is unknown), and the confirmation bit is `value > 0`. The strategy class then selects it with
`LEAK_SIGNAL = name`. `LeakOracleMixin`, placed FIRST in the MRO, ANDs the bit onto the final entry
signal, after every other entry condition and guard of the base strategy:

    LEAK_ORACLE = {"mode": "off"}                                  # default: the base, untouched
    LEAK_ORACLE = {"mode": "perfect"}
    LEAK_ORACLE = {"mode": "flip", "p": 0.3, "seed": 1}            # bit XOR (u < p)
    LEAK_ORACLE = {"mode": "magnitude", "k": 0.8, "seed": 1}       # (r + k*sigma*z) > 0
    LEAK_ORACLE = {"mode": "replay", "file": "/path/bits.feather"} # a predictor's (pair, date, bit)
    LEAK_ORACLE = {"mode": "census"}                               # sinks every candidate, blocks NOTHING

An optional `sigma_fn(strategy, dataframe)` given at registration sets the magnitude-noise scale for a
signal whose value is not a price return (feature 044: a log band-width ratio uses a constant 1); without
it the scale is `trailing_sigma(close, horizon)`.

SAFETY: any mode other than off refuses to run outside backtest/hyperopt (`LeakOracleRefused` when the
strategy is constructed, and again from populate_entry_trend). bot_start is NOT overridden: freqtrade
swallows its exceptions, and BaseStrategy keys NN weights on it (an override would re-key every
model). Off does nothing at all, so a class carrying the mixin stays runnable anywhere.

Noise is a pure function of (seed, pair, bar timestamp), via a vectorised splitmix64 hash, so a bar
gets the same draw in every backtest window, with or without startup candles. Contract:
specs/043-degraded-oracle-sweep/contracts/leak_oracle_api.md.
"""
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ALLOWED_RUNMODES = frozenset({"backtest", "hyperopt"})
MODES = ("off", "perfect", "flip", "magnitude", "replay", "census")
SIGMA_WINDOW = 48  # fully inside BaseStrategy's 64 startup candles (research R4 amendment)

_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


class LeakOracleRefused(RuntimeError):
    """An oracle configuration or run context that must not proceed."""


@dataclass(frozen=True)
class LeakedSignal:
    name: str
    value_fn: Callable
    horizon: int | str
    sigma_fn: Callable | None = None

    def horizon_of(self, strategy) -> int:
        h = self.horizon
        if isinstance(h, str):
            h = getattr(strategy, h)
            h = getattr(h, "value", h)
        h = int(h)
        if h < 1:
            raise LeakOracleRefused(f"leaked signal {self.name!r}: horizon {h} < 1")
        return h


_REGISTRY: dict[str, LeakedSignal] = {}


def _same_fn(a: Callable | None, b: Callable | None) -> bool:
    """Identical object, or identical code (a re-import of the same module -- run_arm's symlinked copy,
    a fresh importlib load -- defines an equal function object)."""
    if a is b:
        return True
    if a is None or b is None:
        return False
    ca, cb = getattr(a, "__code__", None), getattr(b, "__code__", None)
    return ca is not None and cb is not None and ca.co_code == cb.co_code and a.__qualname__ == b.__qualname__


def register_leaked_signal(name: str, value_fn: Callable, horizon: int | str, sigma_fn: Callable | None = None) -> None:
    old = _REGISTRY.get(name)
    if old is not None and not (_same_fn(old.value_fn, value_fn) and old.horizon == horizon
                                and _same_fn(old.sigma_fn, sigma_fn)):
        raise LeakOracleRefused(f"leaked signal {name!r} is already registered with a different function")
    _REGISTRY[name] = LeakedSignal(name, value_fn, horizon, sigma_fn)


def leaked_signal(name: str) -> LeakedSignal:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise LeakOracleRefused(f"no leaked signal registered as {name!r}") from None


# ---------------------------------------------------------------- deterministic per-bar noise

def _splitmix(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = (x + np.uint64(0x9E3779B97F4A7C15)) & _M64
        x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & _M64
        x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & _M64
        return x ^ (x >> np.uint64(31))


def _epoch_seconds(dates) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates), utc=True))
    return (idx.as_unit("ns").asi8 // 10**9).astype(np.uint64)


def bar_uniform(seed: int, pair: str, dates, stream: int = 0) -> np.ndarray:
    """U[0,1) per bar, a pure function of (seed, pair, timestamp, stream)."""
    key = _splitmix(np.array([seed], dtype=np.uint64))[0]
    key = _splitmix(np.array([key ^ np.uint64(zlib.crc32(pair.encode()))], dtype=np.uint64))[0]
    key = _splitmix(np.array([key ^ np.uint64(stream)], dtype=np.uint64))[0]
    h = _splitmix(_epoch_seconds(dates) ^ key)
    return (h >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def bar_normal(seed: int, pair: str, dates) -> np.ndarray:
    """N(0,1) per bar by Box-Muller from streams 1 and 2."""
    u1 = np.clip(bar_uniform(seed, pair, dates, stream=1), 1e-300, 1.0)
    u2 = bar_uniform(seed, pair, dates, stream=2)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def trailing_sigma(close: pd.Series, horizon: int, window: int = SIGMA_WINDOW) -> pd.Series:
    """Causal scale of an h-candle return: std of one-candle log returns over `window` candles x sqrt(h)."""
    lr = np.log(close.astype(float)).diff()
    return lr.rolling(window, min_periods=window).std() * np.sqrt(horizon)


# ---------------------------------------------------------------- the oracle bit

def validate_config(cfg: dict) -> dict:
    if not isinstance(cfg, dict) or cfg.get("mode") not in MODES:
        raise LeakOracleRefused(f"LEAK_ORACLE mode must be one of {MODES}, got {cfg!r}")
    m = cfg["mode"]
    if m in ("flip", "magnitude"):
        if not isinstance(cfg.get("seed"), int) or cfg["seed"] < 0:
            raise LeakOracleRefused(f"{m} needs an int seed >= 0: {cfg!r}")
    if m == "flip" and not (isinstance(cfg.get("p"), (int, float)) and 0.0 <= cfg["p"] <= 0.5):
        raise LeakOracleRefused(f"flip needs p in [0, 0.5]: {cfg!r}")
    if m == "magnitude" and not (isinstance(cfg.get("k"), (int, float)) and cfg["k"] >= 0):
        raise LeakOracleRefused(f"magnitude needs k >= 0: {cfg!r}")
    if m == "replay" and not cfg.get("file"):
        raise LeakOracleRefused(f"replay needs a file: {cfg!r}")
    return cfg


def oracle_bits(r, sigma, cfg: dict, u, z) -> np.ndarray:
    """bit' (int8). A NaN r is never confirmed; a NaN sigma blocks magnitude mode only."""
    r = np.asarray(r, float)
    ok = np.isfinite(r)
    bit = ok & (np.where(ok, r, 0.0) > 0)
    m = cfg["mode"]
    if m in ("perfect", "census"):
        out = bit
    elif m == "flip":
        out = ok & (bit ^ (np.asarray(u) < float(cfg["p"])))
    elif m == "magnitude":
        noisy = r + float(cfg["k"]) * np.asarray(sigma, float) * np.asarray(z, float)
        fin = np.isfinite(noisy)
        out = ok & fin & (np.where(fin, noisy, 0.0) > 0)
    else:
        raise LeakOracleRefused(f"oracle_bits does not handle mode {m!r}")
    return out.astype(np.int8)


def _replay_bits(path: str, pair: str, dates: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(bit', present) for these bars from a (pair, date, bit) feather."""
    t = pd.read_feather(path)
    t = t[t["pair"] == pair]
    m = pd.Series(t["bit"].to_numpy(np.int8), index=pd.DatetimeIndex(pd.to_datetime(t["date"], utc=True)).as_unit("ns"))
    key = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).as_unit("ns")
    got = m.reindex(key)
    present = got.notna().to_numpy()
    return got.fillna(0).to_numpy(np.int8), present


# ---------------------------------------------------------------- the mixin

class LeakOracleMixin:
    """Put FIRST in the MRO: `class X_LO(LeakOracleMixin, X)`."""

    LEAK_SIGNAL: str | None = None
    LEAK_ORACLE: dict = {"mode": "off"}
    LEAK_SINK_DIR: Path = Path(__file__).resolve().parents[3] / "user_data" / "data" / "leak_oracle"
    # Post-model settings: an oracle arm on an NN strategy must resolve its base's weights (044).
    MODEL_KEY_IGNORED = ("LEAK_SIGNAL", "LEAK_ORACLE", "LEAK_SINK_DIR")

    def __init__(self, config: dict, *args, **kwargs) -> None:
        # THE startup refusal. freqtrade runs bot_start (and every analysis call) inside
        # strategy_safe_wrapper, which LOGS an exception and carries on -- found 2026-11-08: a
        # dry-run of the perfect arm kept running after its bot_start refused. An exception raised
        # while the strategy is constructed aborts freqtrade before anything starts.
        rm = (config or {}).get("runmode")
        self._leak_check("__init__", getattr(rm, "value", rm))
        super().__init__(config, *args, **kwargs)

    def _leak_check(self, where: str, mode=None) -> dict:
        cfg = validate_config(dict(self.LEAK_ORACLE))
        if cfg["mode"] == "off":
            return cfg
        if not self.LEAK_SIGNAL:
            raise LeakOracleRefused(f"{type(self).__name__}: LEAK_ORACLE is {cfg} but LEAK_SIGNAL is unset")
        leaked_signal(self.LEAK_SIGNAL)
        if mode is None:
            dp = getattr(self, "dp", None)
            mode = getattr(getattr(dp, "runmode", None), "value", None)
        if mode not in ALLOWED_RUNMODES:
            raise LeakOracleRefused(
                f"{type(self).__name__} ({where}): leak oracle {cfg['mode']!r} is LOOKAHEAD and may only run in "
                f"{sorted(ALLOWED_RUNMODES)}; run mode {mode} refused")
        return cfg

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe = super().populate_entry_trend(dataframe, metadata)
        if dict(self.LEAK_ORACLE).get("mode") == "off":
            return dataframe
        cfg = self._leak_check("populate_entry_trend")
        sig = leaked_signal(self.LEAK_SIGNAL)
        horizon = sig.horizon_of(self)
        pair = metadata["pair"]

        cand = (dataframe["enter_long"] == 1).to_numpy()
        r = np.asarray(sig.value_fn(self, dataframe), float)
        dates = dataframe["date"]
        sigma = (np.asarray(sig.sigma_fn(self, dataframe), float) if sig.sigma_fn is not None
                 else trailing_sigma(dataframe["close"], horizon).to_numpy())
        seed = int(cfg.get("seed", 0))
        u = bar_uniform(seed, pair, dates)
        z = bar_normal(seed, pair, dates)
        n_missing = 0
        if cfg["mode"] == "replay":
            rb, present = _replay_bits(cfg["file"], pair, dates)
            ob = (rb.astype(bool) & np.isfinite(r)).astype(np.int8)
            n_missing = int((cand & ~present).sum())
        else:
            ob = oracle_bits(r, sigma, cfg, u, z)

        if cfg["mode"] != "census":  # census records the candidates and blocks nothing
            dataframe.loc[cand & (ob == 0), "enter_long"] = 0
        self._leak_sink(dataframe, cand, r, sigma, u, z, ob, cfg, horizon, pair, n_missing)
        return dataframe

    def _leak_sink(self, df, cand, r, sigma, u, z, ob, cfg, horizon, pair, n_missing) -> None:
        rows = pd.DataFrame({
            "date": df["date"].to_numpy()[cand],
            "r": r[cand],
            "bit": (np.nan_to_num(r[cand], nan=0.0) > 0).astype(np.int8),
            "sigma": sigma[cand],
            "u": u[cand],
            "z": z[cand],
            "oracle_bit": ob[cand],
            "entered": (df["enter_long"].to_numpy()[cand] == 1).astype(np.int8),
        })
        d = Path(self.LEAK_SINK_DIR) / type(self).__name__
        d.mkdir(parents=True, exist_ok=True)
        first = pd.Timestamp(df["date"].iloc[0]).strftime("%Y%m%d%H%M")
        last = pd.Timestamp(df["date"].iloc[-1]).strftime("%Y%m%d%H%M")
        stem = d / f"{pair.replace('/', '_')}__{first}__{last}"
        rows.to_feather(stem.with_suffix(".feather"))
        meta = {"class": type(self).__name__, "pair": pair, "mode": cfg["mode"],
                "level": cfg.get("p", cfg.get("k")), "seed": cfg.get("seed"), "file": cfg.get("file"),
                "signal": self.LEAK_SIGNAL, "horizon": horizon,
                "n_nan_horizon": int((cand & ~np.isfinite(r)).sum()),
                "n_candidates": int(cand.sum()), "n_replay_missing": n_missing}
        stem.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
