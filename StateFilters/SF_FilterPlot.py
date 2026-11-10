"""Plot the 049 state-space filters (research/nonlinear_noisy) on any pair and range. PLOT ONLY: never enters.

Every filter runs through utils/StateFilters.Rolling, so a re-plot or a live refresh processes only new candles
(the rolling-friendly replacement for the old FBB_KalmanSIMD pattern). Parameters come from
research/nonlinear_noisy/results/params.json (2021 fits / span-16 smoother tuning); defaults if absent.

  main plot : close, Kalman trend level, EMA(6)/EMA(48) on raw close vs on the Kalman level, + crossing markers
  velocity  : Kalman velocity (bp/bar) with its +-2 sigma band
  MACD      : MACD histogram on raw close vs on the Kalman level; actual crossings; projected crossings
              (trend+accel filter on the histogram, extrapolated PROJ_H bars)
  IMM       : P(trend), P(chop), P(turbulent)
  surprise  : NIS (EMA 16) and the signed innovation z of each bar
  breaks    : BOCPD P(run length <= 16 bars)
  vol regime: Markov-switching P(high variance), particle-filter P(turbulent)
  vs BTC    : time-varying beta to BTC and residual z (EMA 16)

    zsh user_data/strategies/scripts/plot_strat.sh -c user_data/strategies/config/config_wf.json \\
        -n 14 StateFilters SF_FilterPlot SOL/USDT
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
import utils.StateFilters as SF  # noqa: E402

PARAMS = STRAT / "research" / "nonlinear_noisy" / "results" / "params.json"
PROJ_H = 16
_MK = lambda sym, col: {"color": col, "plotly": {"mode": "markers", "marker": {"symbol": sym, "size": 9}}}  # noqa: E731


def _default_params(v: float = 1e-5) -> dict:
    a = 2 / 17
    q = a * a * v / (1 - a)
    return {"trend": {"q_level": q, "q_vel": 1e-3 * q, "r": v}, "level": {"q": q, "r": v},
            "imm": {"r": v, "q_level": q, "q_vel_trend": 1e-3 * q, "q_vel_chop": 1e-2 * q, "turb_mult": 10.0, "p_stay": 0.995},
            "ms": {"var_low": v / 3, "var_high": 3 * v, "p_ll": 0.97, "p_hh": 0.9}, "bocpd": {"var0": v},
            "pf": {"mu_calm": float(np.log(v / 3)), "mu_turb": float(np.log(3 * v)), "phi": 0.98, "sig_h": 0.15,
                   "p_stay": 0.995, "n_particles": 500, "seed": 49},
            "tv_beta": {"q_alpha": v * 1e-6, "q_beta": 1e-6, "r": v}}


def _crosses(a: pd.Series, b: pd.Series, where: pd.Series):
    s = np.sign(a - b)
    up = (s > 0) & (s.shift(1) <= 0)
    dn = (s < 0) & (s.shift(1) >= 0)
    return where.where(up), where.where(dn)


class SF_FilterPlot(IStrategy):
    timeframe = "15m"
    startup_candle_count = 1000
    minimal_roi = {"0": 100.0}
    stoploss = -0.99
    can_short = False
    process_only_new_candles = True

    plot_config = {
        "main_plot": {
            "close": {"color": "lightsteelblue"},
            "kf_price": {"color": "black"},
            "ema6_raw": {"color": "orange"}, "ema48_raw": {"color": "saddlebrown"},
            "ema6_kf": {"color": "deepskyblue"}, "ema48_kf": {"color": "navy"},
            "x_raw_up": _MK("triangle-up", "orange"), "x_raw_dn": _MK("triangle-down", "orange"),
            "x_kf_up": _MK("triangle-up", "navy"), "x_kf_dn": _MK("triangle-down", "navy"),
        },
        "subplots": {
            "velocity bp/bar": {"vel_bp": {"color": "black"}, "vel_hi": {"color": "lightgray"},
                                "vel_lo": {"color": "lightgray"}, "zero": {"color": "gray"}},
            "MACD hist": {"macd_raw": {"color": "orange"}, "macd_kf": {"color": "navy"},
                          "m_up": _MK("triangle-up", "green"), "m_dn": _MK("triangle-down", "red"),
                          "m_proj_up": _MK("circle-open", "green"), "m_proj_dn": _MK("circle-open", "red")},
            "IMM": {"p_trend": {"color": "green"}, "p_chop": {"color": "gray"}, "p_turbulent": {"color": "red"}},
            "surprise": {"nis_ema16": {"color": "purple"}, "innov_z": {"color": "plum", "type": "bar"}},
            "breaks": {"p_short_run": {"color": "darkorange"}},
            "vol regime": {"ms_p_high_var": {"color": "crimson"}, "pf_p_turbulent": {"color": "teal"}},
            "vs BTC": {"beta_btc": {"color": "goldenrod"}, "resid_z_ema16": {"color": "slategray"}},
        },
    }

    _roll: dict = {}

    def informative_pairs(self):
        return [("BTC/USDT", self.timeframe)]

    def _params(self, pair: str, z: np.ndarray) -> dict:
        try:
            return json.loads(PARAMS.read_text())["pairs"][pair.split("/")[0]]
        except Exception:
            return _default_params(float(np.nanvar(np.diff(z))))

    def _rollers(self, p: dict) -> dict:
        t, m = p["trend"], p["ms"]
        lz = lambda d: (np.log(d["close"].to_numpy(float)),)                      # noqa: E731
        lr = lambda d: (np.r_[np.nan, np.diff(np.log(d["close"].to_numpy(float)))],)  # noqa: E731
        return {
            "trend": SF.Rolling(lambda z, b, state=None: SF.kf_local_trend(z, b, t["q_level"], t["q_vel"], t["r"], state=state), lz),
            "imm": SF.Rolling(lambda z, b, state=None: SF.imm_trend_chop(z, b, state=state, **p["imm"]), lz),
            "bocpd": SF.Rolling(lambda r, b, state=None: SF.bocpd_returns(r, b, var0=p["bocpd"]["var0"], state=state), lr),
            "ms": SF.Rolling(lambda r, b, state=None: SF.ms_variance(r, b, m["var_low"], m["var_high"], m["p_ll"], m["p_hh"], state=state), lr),
            "pf": SF.Rolling(lambda r, b, state=None: SF.pf_regime_vol(r, b, state=state, **p["pf"]), lr),
        }

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        pair = metadata["pair"]
        df = dataframe
        z = np.log(df["close"].to_numpy(float))
        if pair not in self._roll:
            self._roll[pair] = (self._params(pair, z), None)
            self._roll[pair] = (self._roll[pair][0], self._rollers(self._roll[pair][0]))
        p, R = self._roll[pair]
        tr = R["trend"].update(pair, df)
        df["kf_price"] = np.exp(tr["level"].to_numpy())
        df["vel_bp"] = 1e4 * tr["velocity"]
        sd = 1e4 * np.sqrt(tr["velocity_var"])
        df["vel_hi"], df["vel_lo"], df["zero"] = df["vel_bp"] + 2 * sd, df["vel_bp"] - 2 * sd, 0.0
        df["nis_ema16"] = tr["nis"].ewm(span=16, adjust=False, ignore_na=True).mean().to_numpy()
        df["innov_z"] = (tr["innov"] / np.sqrt(tr["innov_var"])).to_numpy()
        for n in (6, 48):
            df[f"ema{n}_raw"] = df["close"].ewm(span=n, adjust=False).mean()
            df[f"ema{n}_kf"] = df["kf_price"].ewm(span=n, adjust=False).mean()
        df["x_raw_up"], df["x_raw_dn"] = _crosses(df["ema6_raw"], df["ema48_raw"], df["ema6_raw"])
        df["x_kf_up"], df["x_kf_dn"] = _crosses(df["ema6_kf"], df["ema48_kf"], df["ema6_kf"])
        # MACD histogram (12, 26, 9) on raw close and on the Kalman level
        for src, col in (("close", "macd_raw"), ("kf_price", "macd_kf")):
            macd = df[src].ewm(span=12, adjust=False).mean() - df[src].ewm(span=26, adjust=False).mean()
            df[col] = macd - macd.ewm(span=9, adjust=False).mean()
        zero = pd.Series(0.0, index=df.index)
        df["m_up"], df["m_dn"] = _crosses(df["macd_raw"], zero, zero)
        # projected crossings: trend + accel filter on the raw histogram, extrapolated PROJ_H bars
        h = df["macd_raw"].to_numpy(float)
        v = float(np.nanvar(np.diff(h))) or 1e-12
        a = 2 / 9
        q = a * a * v / (1 - a)
        o, _ = SF.kf_trend_accel(h, SF.bar_index(df["date"]), q, 1e-2 * q, 1e-4 * q, v)
        k = np.arange(1, PROJ_H + 1)
        path = o["level"][:, None] + o["velocity"][:, None] * k + 0.5 * o["accel"][:, None] * k * k
        now = np.sign(h)
        will_up = (now < 0) & (path > 0).any(1)
        will_dn = (now > 0) & (path < 0).any(1)
        df["m_proj_up"] = np.where(will_up & ~np.r_[False, will_up[:-1]], 0.0, np.nan)
        df["m_proj_dn"] = np.where(will_dn & ~np.r_[False, will_dn[:-1]], 0.0, np.nan)
        im = R["imm"].update(pair, df)
        for c in ("p_trend", "p_chop", "p_turbulent"):
            df[c] = im[c].to_numpy()
        df["p_short_run"] = R["bocpd"].update(pair, df)["p_short_run"].to_numpy()
        df["ms_p_high_var"] = R["ms"].update(pair, df)["p_high_var"].to_numpy()
        df["pf_p_turbulent"] = R["pf"].update(pair, df)["p_turbulent"].to_numpy()
        df["beta_btc"], df["resid_z_ema16"] = np.nan, np.nan
        if pair != "BTC/USDT" and self.dp is not None:
            try:
                btc = self.dp.get_pair_dataframe("BTC/USDT", self.timeframe)
                br = np.log(btc.set_index(pd.to_datetime(btc["date"], utc=True))["close"]).diff()
                x = br.reindex(pd.to_datetime(df["date"], utc=True)).to_numpy(float)
                rr = np.r_[np.nan, np.diff(z)]
                tb = p["tv_beta"]
                o, _ = SF.kf_tv_beta(rr, x, SF.bar_index(df["date"]), tb["q_alpha"], tb["q_beta"], tb["r"])
                df["beta_btc"] = o["beta"]
                df["resid_z_ema16"] = pd.Series(o["resid_z"]).ewm(span=16, adjust=False, ignore_na=True).mean().to_numpy()
            except Exception:
                pass
        return df

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        return dataframe
