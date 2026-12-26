# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Stronger volatility tilt (research/vol_tilt/preregistration.json, study 104): _vol_size.py's sizing with m = 2p in place
of 0.5 + p (same volatility, same frozen pools). No pool (2022 Q1) -> m = 1.

  VS_PL = k   placebo: m = p + p', p' = the arm's percentiles of this fold rotated by a random offset
              (research/vol_tilt/arm_seq.json, written after the arm runs)
The blind fold f16 reads 096's frozen pools_f16.json and research/vol_tilt/arm_seq_f16.json, and refuses to run without
them. Backtests only. Decisions are logged beside 096's, in research/vol_sizer/sidecar/<class>.jsonl.
"""
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from _vol_size import VolSizeMixin, _load, percentile, rotated, where


@lru_cache(2)
def _seq(x: str) -> dict:
    return json.loads((Path(__file__).resolve().parents[1] / "research" / "vol_tilt" / f"arm_seq{x}.json").read_text())


class VolTiltMixin(VolSizeMixin):
    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        if self.dp.runmode.value != "backtest":
            raise ValueError("volatility tilt is a backtest-only research class")
        t = pd.Timestamp(current_time)
        period, fold, seed = where(type(self).__name__)
        x = "_f16" if period == "f16" else ""
        v = self._vs_v(pair, t)
        pool = _load(f"pools{x}.json")[period][str(seed)].get(fold)
        if x and not pool:
            raise ValueError("volatility tilt: no frozen pool for f16")
        m = 1.0
        if pool:
            p = percentile(pool, v)
            m = p + (p if self.VS_PL is None else rotated(_seq(x)[fold], self.VS_PL, fold, pair, t.isoformat()))
        # past 096's own sizing: straight to the strategy below it
        out = super(VolSizeMixin, self).custom_stake_amount(pair, current_time, current_rate, proposed_stake * m, min_stake,
                                                            max_stake, leverage, entry_tag, side, **kwargs)
        self._vs_log({"pair": pair, "time": t.isoformat(), "fold": fold, "v": v, "m": m, "out": round(float(out), 2),
                      "max_stake": round(float(max_stake), 2)})
        return min(out, max_stake)
