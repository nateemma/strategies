"""049: filter quantities and baselines at each width-book trade's signal bar (shared by screens c and d)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.indicator_screen import harvest as H
from research.nonlinear_noisy import common as C

PAIR_Q = ("kf_velocity_z", "kf_accel_z", "kf_nis_ema16", "kf_innov_z", "akf_snr", "imm_p_trend", "imm_p_turbulent",
          "bocpd_p_short", "bocpd_log_erl", "ms_p_high_var", "pf_p_turbulent", "beta_btc", "resid_z_ema16")
BTC_Q = ("kf_velocity_z", "ms_p_high_var", "imm_p_turbulent")


def _at(frame: pd.DataFrame, t: pd.Series, cols) -> pd.DataFrame:
    f = frame.set_index(pd.DatetimeIndex(pd.to_datetime(frame["date"], utc=True)))
    v = f.reindex(pd.DatetimeIndex(pd.to_datetime(t, utc=True)))
    out = v[list(cols)].copy()
    out[v["warmup"].fillna(True).to_numpy(bool)] = np.nan
    return out.reset_index(drop=True)


def breadth() -> pd.Series:
    """Median kf_velocity_z across the 10 pairs at each date (non-warm-up values only)."""
    cols = []
    for p in C.ALTS:
        f = pd.read_feather(C.FILTERS / f"{p}.feather", columns=["date", "kf_velocity_z", "warmup"])
        s = f.set_index(pd.DatetimeIndex(pd.to_datetime(f["date"], utc=True)))["kf_velocity_z"].where(~f["warmup"].to_numpy())
        cols.append(s.rename(p))
    return pd.concat(cols, axis=1).median(axis=1, skipna=True)


def build(tr: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=tr.index)
    btc = pd.read_feather(C.FILTERS / "BTC.feather")
    bq = _at(btc, tr["t"], BTC_Q + ("close",))
    for c in BTC_Q:
        out[f"btc_{c}"] = bq[c].to_numpy()
    bc = btc.set_index(pd.DatetimeIndex(pd.to_datetime(btc["date"], utc=True)))["close"]
    dd = bc / bc.rolling(2880, min_periods=96).max()
    out["btc_drawdown_ratio"] = dd.reindex(pd.DatetimeIndex(pd.to_datetime(tr["t"], utc=True))).to_numpy()
    out["breadth_velocity_z"] = breadth().reindex(pd.DatetimeIndex(pd.to_datetime(tr["t"], utc=True))).to_numpy()
    cb = H.read_cache("BTC/USDT", ["base:atr_pct_roll"])
    cbs = cb.set_index(pd.DatetimeIndex(pd.to_datetime(cb["date"], utc=True)))["base:atr_pct_roll"]
    out["btc_atr_pct_roll"] = cbs.reindex(pd.DatetimeIndex(pd.to_datetime(tr["t"], utc=True))).to_numpy()
    out.attrs["btc_atr_2021_median"] = float(cbs[cbs.index < C.FIT_END].median())
    for c in PAIR_Q + ("atr_pct_roll", "dymi_period"):
        out[c] = np.nan
    for pair, g in tr.groupby("pair"):
        f = pd.read_feather(C.FILTERS / f"{pair.split('/')[0]}.feather")
        q = _at(f, g["t"], [c for c in PAIR_Q if c in f.columns])
        for c in q.columns:
            out.loc[g.index, c] = q[c].to_numpy()
        ca = H.read_cache(pair, ["base:atr_pct_roll", "base:dymi_period"])
        cs = ca.set_index(pd.DatetimeIndex(pd.to_datetime(ca["date"], utc=True)))
        v = cs.reindex(pd.DatetimeIndex(pd.to_datetime(g["t"], utc=True)))
        out.loc[g.index, "atr_pct_roll"] = v["base:atr_pct_roll"].to_numpy()
        out.loc[g.index, "dymi_period"] = v["base:dymi_period"].to_numpy()
    out["burst"] = np.where(out["dymi_period"].notna(), (out["dymi_period"] < 14).astype(float), np.nan)
    return out
