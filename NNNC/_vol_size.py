# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Volatility stake-up (research/vol_sizer/preregistration.json, study 096): an entry's stake before the liquidity cap,
the bear sizing and the wallet limit is multiplied by m = 0.5 + p, where p is the percentile of V among the V of the
book's entries before the fold (research/vol_sizer/pools.json). V = standard deviation of the last 64 fifteen-minute log
returns up to the signal bar. No pool (2022 Q1) -> m = 1. The blind fold f16 reads its own frozen files (pools_f16.json,
arm_seq_f16.json) and refuses to run without them.

  VS_PL = k   placebo: m is taken from the arm's own sequence of multipliers in this fold, rotated by a random offset
              (research/vol_sizer/arm_seq.json, written after the arm runs)
Entries and exits are the book's own. Decisions are logged to research/vol_sizer/sidecar/<class>.jsonl. Backtests only.
"""
import json
import re
from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1] / "research" / "vol_sizer"
SIDECAR = HERE / "sidecar"
W = 64
_STARTED: set = set()
_JSON: dict = {}


def _load(name: str) -> dict:
    if name not in _JSON:
        _JSON[name] = json.loads((HERE / name).read_text())
    return _JSON[name]


def where(cls: str) -> tuple:
    """(period, fold, seed) of a fold class name"""
    m = re.search(r"_(f\d\d)(_s2)?$", cls)
    if not m:
        raise ValueError(f"{cls}: not a fold class")
    period = "f16" if m.group(1) == "f16" else "y22" if "_Y22_" in cls else "f15" if "_F15_" in cls else "wf"
    return period, m.group(1), (2 if m.group(2) else 1)


def percentile(pool: list, v: float) -> float:
    return (bisect_left(pool, v) + bisect_right(pool, v)) / 2 / len(pool)


def rotated(seq: list, k: int, fold: str, pair: str, t: str) -> float:
    """the arm's multiplier for this entry (or, if the arm had no such entry, its latest one by then), rotated"""
    n = len(seq)
    if n < 2:
        return 1.0
    i = next((j for j, r in enumerate(seq) if r[0] == t and r[1] == pair), None)
    if i is None:
        i = max(bisect_right([r[0] for r in seq], t) - 1, 0)
    return float(seq[(i + int(np.random.default_rng([k, int(fold[1:])]).integers(1, n))) % n][2])


class VolSizeMixin:
    VS_ON = False
    VS_PL = None
    MODEL_KEY_IGNORED = ("VS_ON", "VS_PL")
    MODEL_KEY_METHODS_IGNORED = ("custom_stake_amount", "_vs_log", "_vs_v")

    def _vs_log(self, rec: dict) -> None:
        SIDECAR.mkdir(parents=True, exist_ok=True)
        f = SIDECAR / f"{type(self).__name__}.jsonl"
        mode = "a" if f in _STARTED else "w"
        _STARTED.add(f)
        with f.open(mode) as fh:
            fh.write(json.dumps(rec) + "\n")

    def _vs_v(self, pair: str, t: pd.Timestamp) -> float:
        df, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.timeframe)
        d = df[["date", "close"]].iloc[-(W + 1):]
        if pd.Timestamp(d["date"].iloc[-1]) != t.floor("15min") - pd.Timedelta(minutes=15):
            raise ValueError(f"volatility sizing: last bar {d['date'].iloc[-1]} is not the signal bar of {t}")
        return float(np.diff(np.log(d["close"].to_numpy(float))).std(ddof=1))

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        m = 1.0
        if self.VS_ON:
            if self.dp.runmode.value != "backtest":
                raise ValueError("volatility sizing is a backtest-only research class")
            t = pd.Timestamp(current_time)
            period, fold, seed = where(type(self).__name__)
            x = "_f16" if period == "f16" else ""
            v = self._vs_v(pair, t)
            if self.VS_PL is None:
                pool = _load(f"pools{x}.json")[period][str(seed)].get(fold)
                if x and not pool:
                    raise ValueError("volatility sizing: no frozen pool for f16")
                m = 0.5 + percentile(pool, v) if pool else 1.0
            else:
                m = rotated(_load(f"arm_seq{x}.json")[fold], self.VS_PL, fold, pair, t.isoformat())
        out = super().custom_stake_amount(pair, current_time, current_rate, proposed_stake * m, min_stake,
                                          max_stake, leverage, entry_tag, side, **kwargs)
        if self.VS_ON:
            self._vs_log({"pair": pair, "time": t.isoformat(), "fold": fold, "v": v, "m": m, "out": round(float(out), 2),
                          "max_stake": round(float(max_stake), 2)})
        return min(out, max_stake)
