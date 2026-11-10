"""049 T006 (R3): every filter per pair over the full 15m history with params.json ->
results/filters/<pair>.feather (gitignored), with warm-up / gap flags. No P&L is read.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nonlinear_noisy.series
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

import utils.StateFilters as SF
from research.nonlinear_noisy import common as C


def run_pair(d: pd.DataFrame, p: dict, btc_r: pd.Series | None) -> pd.DataFrame:
    z = np.log(d["close"].to_numpy(float))
    bars = SF.bar_index(d["date"])
    r = np.r_[np.nan, np.diff(z)]
    t, m = p["trend"], p["ms"]
    out = {"date": d["date"].to_numpy(), "close": d["close"].to_numpy(float)}
    lt, _ = SF.kf_local_trend(z, bars, t["q_level"], t["q_vel"], t["r"])
    out.update(kf_level=lt["level"], kf_velocity=lt["velocity"], kf_velocity_z=lt["velocity_z"],
               kf_nis=lt["nis"], kf_innov_z=lt["innov"] / np.sqrt(lt["innov_var"]))
    ll, _ = SF.kf_local_level(z, bars, p["level"]["q"], p["level"]["r"])
    out["kf_ll_level"] = ll["level"]
    ac, _ = SF.kf_trend_accel(z, bars, p["accel"]["q_level"], p["accel"]["q_vel"], p["accel"]["q_acc"], p["accel"]["r"])
    av = ac["accel"]
    out["kf_accel"] = av
    rb, _ = SF.kf_local_trend(z, bars, t["q_level"], t["q_vel"], t["r"], robust_c=2.5)
    out.update(rkf_level=rb["level"], rkf_velocity_z=rb["velocity_z"], rkf_innov_z=rb["innov"] / np.sqrt(rb["innov_var"]))
    ad, _ = SF.kf_local_trend(z, bars, t["q_level"], t["q_vel"], t["r"], adapt_b=0.01)
    out.update(akf_level=ad["level"], akf_snr=ad["snr"])
    im, _ = SF.imm_trend_chop(z, bars, **p["imm"])
    out.update(imm_level=im["level"], imm_p_trend=im["p_trend"], imm_p_chop=im["p_chop"], imm_p_turbulent=im["p_turbulent"])
    bo, _ = SF.bocpd_returns(r, bars, var0=p["bocpd"]["var0"])
    out.update(bocpd_p_short=bo["p_short_run"], bocpd_log_erl=np.log1p(bo["exp_run_length"]))
    ms, _ = SF.ms_variance(r, bars, m["var_low"], m["var_high"], m["p_ll"], m["p_hh"])
    out["ms_p_high_var"] = ms["p_high_var"]
    pf, _ = SF.pf_regime_vol(r, bars, **p["pf"])
    out.update(pf_p_turbulent=pf["p_turbulent"], pf_exp_log_var=pf["exp_log_var"])
    if btc_r is not None:
        x = btc_r.reindex(d["date"]).to_numpy(float)
        tb, _ = SF.kf_tv_beta(r, x, bars, p["tv_beta"]["q_alpha"], p["tv_beta"]["q_beta"], p["tv_beta"]["r"])
        out.update(beta_btc=tb["beta"], resid_z=tb["resid_z"])
    df = pd.DataFrame(out)
    df["kf_nis_ema16"] = df["kf_nis"].ewm(span=16, adjust=False, ignore_na=True).mean()
    df["kf_accel_z"] = df["kf_accel"] / df["kf_accel"].rolling(960, min_periods=96).std()
    if "resid_z" in df:
        df["resid_z_ema16"] = df["resid_z"].ewm(span=16, adjust=False, ignore_na=True).mean()
    gap = np.r_[0, np.diff(bars)] - 1
    warm = np.zeros(len(df), bool)
    warm[:C.WARMUP] = True
    for i in np.where(gap > C.GAP_FLAG_BARS)[0]:
        warm[i:i + C.GAP_WARMUP] = True
    df["warmup"] = warm
    return df


def main() -> int:
    P = json.loads(C.PARAMS.read_text())["pairs"]
    C.FILTERS.mkdir(parents=True, exist_ok=True)
    btc = C.load("BTC")
    btc_r = btc.set_index("date")["close"].pipe(np.log).diff()
    times = {}
    for pair in C.PAIRS:
        t0 = time.time()
        d = C.load(pair)
        df = run_pair(d, P[pair], None if pair == "BTC" else btc_r)
        df.to_feather(C.FILTERS / f"{pair}.feather")
        times[pair] = round(time.time() - t0, 2)
        print(f"  {pair}: {len(df)} bars, {times[pair]}s", flush=True)
    C.write_json(C.RESULTS / "series.json", {"seconds": times, "total_seconds": round(sum(times.values()), 1),
                                              "columns": [c for c in df.columns]})
    print(f"series: {sum(times.values()):.1f}s total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
