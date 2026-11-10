"""Plot the 050 online Koopman / EDMD spectra (research/koopman_dmd). PLOT ONLY: never enters.

The estimator (utils/KoopmanDMD) carries its state per pair: a re-plot or a live refresh only processes new candles.
  main     : close; projected close 16 bars ahead from the full-dictionary K and from the returns-only AR(4) K,
             drawn at t + 16 (on top of the close it predicts)
  spectrum : spectral radius and dominant |lambda|, with the unit line
  period   : log dominant period (bars); damping
  vol mode : modulus and amplitude of the mode loading most on squared returns
  gate     : the source's rule (dominant |lambda| >= 1 and Im > 0)
  baselines: EW AR(1) of returns, variance ratio VR16

    zsh user_data/strategies/scripts/plot_strat.sh -c user_data/strategies/config/config_wf.json \\
        -n 14 StateFilters KD_KoopmanPlot SOL/USDT
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.strategy import IStrategy

STRAT = Path(__file__).resolve().parents[1]
sys.path.append(str(STRAT))
import utils.KoopmanDMD as KD  # noqa: E402
import utils.StateFilters as SF  # noqa: E402
from research.koopman_dmd import baselines as B  # noqa: E402

PARAMS = STRAT / "research" / "koopman_dmd" / "results" / "params.json"
H = 16


class KD_KoopmanPlot(IStrategy):
    timeframe = "15m"
    startup_candle_count = 1500
    minimal_roi = {"0": 100.0}
    stoploss = -0.99
    can_short = False
    process_only_new_candles = True
    plot_config = {
        "main_plot": {"close": {"color": "lightsteelblue"}, "proj_close_full": {"color": "crimson"},
                      "proj_close_ar": {"color": "gray"}},
        "subplots": {
            "spectrum": {"spectral_radius": {"color": "black"}, "dom_modulus": {"color": "royalblue"}, "one": {"color": "lightgray"}},
            "period / damping": {"dom_log_period": {"color": "purple"}, "dom_damping_x100": {"color": "darkorange"}},
            "vol mode": {"vol_mode_modulus": {"color": "crimson"}, "vol_mode_amp": {"color": "teal"}},
            "source gate": {"gate_c1": {"color": "green", "type": "bar"}},
            "baselines": {"b_ar1": {"color": "slategray"}, "b_vr16": {"color": "goldenrod"}},
        },
    }
    _cache: dict = {}

    def _scales(self, pair):
        try:
            return json.loads(PARAMS.read_text())["pairs"][pair.split("/")[0]]
        except Exception:
            return {"s_r": 0.005, "s_m": 0.02, "mu_v": 7.0, "s_v": 1.5}

    def _run(self, pair, df, kind):
        key = (pair, kind)
        dates = pd.DatetimeIndex(pd.to_datetime(df["date"], utc=True))
        c = self._cache.get(key)
        if c is not None and c["out"].index[0] <= dates[0] and c["last"] in dates:
            new = dates > c["last"]
            if new.any():
                sub = df.loc[new]
                o, st = KD.run(sub["close"].to_numpy(float), sub["volume"].to_numpy(float), SF.bar_index(sub["date"]),
                               self._scales(pair), kind, state=c["state"])
                c["out"] = pd.concat([c["out"], pd.DataFrame({k: v for k, v in o.items() if np.ndim(v) == 1}, index=dates[new])])
                c["state"], c["last"] = st, dates[-1]
        else:
            o, st = KD.run(df["close"].to_numpy(float), df["volume"].to_numpy(float), SF.bar_index(df["date"]),
                           self._scales(pair), kind)
            c = {"out": pd.DataFrame({k: v for k, v in o.items() if np.ndim(v) == 1}, index=dates), "state": st, "last": dates[-1]}
            self._cache[key] = c
        return c["out"].reindex(dates).reset_index(drop=True)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        pair, df = metadata["pair"], dataframe
        f = self._run(pair, df, "full")
        a = self._run(pair, df, "ar")
        for k in ("spectral_radius", "dom_modulus", "dom_log_period", "vol_mode_modulus", "vol_mode_amp"):
            df[k] = f[k].to_numpy()
        df["dom_damping_x100"] = 100 * f["dom_damping"].to_numpy()
        df["one"] = 1.0
        df["gate_c1"] = ((f["dom_modulus"] >= 1) & (f["dom_complex"] > 0)).astype(float).to_numpy()
        df["proj_close_full"] = (df["close"] * np.exp(f["proj_16"].to_numpy())).shift(H)
        df["proj_close_ar"] = (df["close"] * np.exp(a["proj_16"].to_numpy())).shift(H)
        r = np.r_[np.nan, np.diff(np.log(df["close"].to_numpy(float)))]
        df["b_ar1"] = B.ew_ar1(r / self._scales(pair)["s_r"])
        df["b_vr16"] = B.vr16(r)
        return df

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        return dataframe
