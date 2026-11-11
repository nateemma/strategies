"""052 option 2: offline screen of LOWER profit-lock levels on the w_free trades (no freqtrade).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear_fixes.lock_screen

Per w_free trade (1583, the 044 `off` arm = w_free control), replay its own 15m candles:
  trigger  first candle j in the trade whose high >= open * 1.01 (fixed, as arm A);
  active   from candle j+1 (callbacks see closed candles only: the mixin keys on the analysed frame);
  fill     first active candle whose low <= the lock price, at min(lock, candle open), before the actual exit.
A locked trade's result = fill / open - 1 - round-trip fee; otherwise the actual result stands.
open = the fill candle's open (backtest entry). Knock-on effects (freed slots, re-entries) are NOT modelled.

Levels: open*(1+L) for L in LEVELS, and open*(1 - m * atr_pct_roll[signal bar]) for m in ATR_MULTS.

Calibration (instrument, BEFORE reading levels): L = +0.25% is arm A. For trades with the same pair/open in w_free
and bf_lock, the replayed lock/no-lock call must agree with the arm's exit on >= 90%.
Detector amended after the first run (agreement 0.8995): arm lock fills that gapped below the lock price
(profit < -0.1%) were missed by the +0.25% band; an arm lock = a stop / trailing-stop exit that closes EARLIER
than the control trade. All 141 first-run disagreements were such fills (arm median -0.49%, replay -0.59%).

Rule written before running: a level is SCREEN_PASS when replay delta pp > 0 in E0 and >= 0 in early AND late.
Only a SCREEN_PASS level goes to a pre-registered backtest arm.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.bear_fixes import common as C
from research.indicator_screen import harvest as H

DATA = C.STRAT.parents[0] / "data" / "binanceus"
OUT = C.STRAT / "research" / "bear_fixes" / "lock_screen.json"
BAR = pd.Timedelta(minutes=15)
TRIGGER = 0.01
FEE = 0.001                      # per side
LEVELS = (0.0025, 0.0, -0.005, -0.01, -0.015, -0.02)
ATR_MULTS = (1.0, 1.5, 2.0)


def _ohlc(pair):
    d = pd.read_feather(DATA / f"{pair.replace('/', '_')}-15m.feather", columns=["date", "open", "high", "low"])
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.drop_duplicates("date").set_index("date").sort_index()


def paths(t: pd.DataFrame) -> pd.DataFrame:
    """Per trade: open price, trigger candle index, and the held candles' open/low (as arrays)."""
    rows = []
    for pair, g in t.groupby("pair"):
        o = _ohlc(pair)
        ca = H.read_cache(pair, ["base:atr_pct_roll"])
        atr = ca.set_index(pd.DatetimeIndex(pd.to_datetime(ca["date"], utc=True)))["base:atr_pct_roll"]
        for i, r in g.iterrows():
            w = o.loc[r["open_date"]: r["close_date"] - BAR]
            if not len(w):
                rows.append((i, np.nan, None, None, None, np.nan))
                continue
            op = float(w["open"].iloc[0])
            hit = np.flatnonzero(w["high"].to_numpy() >= op * (1 + TRIGGER))
            a = atr.asof(r["open_date"] - BAR)
            rows.append((i, op, int(hit[0]) if len(hit) else None, w["open"].to_numpy(), w["low"].to_numpy(),
                         float(a) if pd.notna(a) else np.nan))
    p = pd.DataFrame(rows, columns=["i", "op", "trig", "opens", "lows", "atr"]).set_index("i")
    return p.loc[t.index]


def replay(p: pd.DataFrame, lock_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> (locked bool, locked ratio) per trade."""
    locked = np.zeros(len(p), bool)
    ratio = np.full(len(p), np.nan)
    for k, (op, trig, opens, lows) in enumerate(zip(p["op"], p["trig"], p["opens"], p["lows"])):
        if trig is None or trig != trig or not np.isfinite(lock_px[k]):
            continue
        lv = lock_px[k]
        for j in range(int(trig) + 1, len(lows)):
            if lows[j] <= lv:
                locked[k] = True
                ratio[k] = min(lv, opens[j]) / op - 1 - 2 * FEE
                break
    return locked, ratio


def score(t, p, name, lock_px) -> dict:
    locked, ratio = replay(p, lock_px)
    new_abs = np.where(locked, ratio * t["stake_amount"].to_numpy(float), t["profit_abs"].to_numpy(float))
    d_pp = (new_abs - t["profit_abs"].to_numpy(float)) * t["scale_pp_per_abs"].to_numpy(float)
    out = {"level": name}
    for era in ("E0", "early", "late"):
        m = (t["era"] == era).to_numpy()
        win_tp = m & locked & (t["exit"] == "take_profit").to_numpy()
        lose = m & locked & (t["profit_abs"] < 0).to_numpy()
        out[era] = {"locked": int((m & locked).sum()), "clipped_tp": int(win_tp.sum()),
                    "capped_losers": int(lose.sum()), "delta_pp": round(float(d_pp[m].sum()), 3),
                    "tp_cost_pp": round(float(d_pp[win_tp].sum()), 3), "loser_gain_pp": round(float(d_pp[lose].sum()), 3)}
    b = ((pd.to_datetime(t["open_date"], utc=True) >= C_B25[0]) & (pd.to_datetime(t["open_date"], utc=True) < C_B25[1])).to_numpy()
    out["b25_delta_usdt"] = round(float((new_abs - t["profit_abs"].to_numpy(float))[b].sum()), 2)
    out["screen_pass"] = bool(out["E0"]["delta_pp"] > 0 and out["early"]["delta_pp"] >= 0 and out["late"]["delta_pp"] >= 0)
    return out, locked


C_B25 = (pd.Timestamp("2025-10-06", tz="UTC"), pd.Timestamp("2026-07-01", tz="UTC"))


def calibrate(t, locked_a) -> dict:
    """Arm A (bf_lock + bf_lock_y22) vs the +0.25% replay, on trades with an identical pair/open in both."""
    from research.bear_fixes.judge import _key, _trades

    arm = pd.concat([_trades("bf_lock"), _trades("bf_lock_y22")])
    k = _key(t)
    ctl_close = dict(zip(k, t["close_date"]))
    ak = _key(arm)
    arm_lock = arm["exit_reason"].astype(str).str.strip().isin(["stop_loss", "trailing_stop_loss"]).to_numpy() & \
        np.array([pd.Timestamp(c, tz="UTC") < ctl_close.get(x, pd.Timestamp.max.tz_localize("UTC"))
                  for c, x in zip(pd.to_datetime(arm["close_date"], utc=True).dt.tz_localize(None), ak)])
    al = dict(zip(ak, arm_lock))
    both = k.isin(al.keys()).to_numpy()
    agree = np.array([locked_a[i] == al[kk] for i, kk in enumerate(k) if both[i]])
    return {"shared_trades": int(both.sum()), "agree": round(float(agree.mean()), 4) if len(agree) else None,
            "ok": bool(len(agree) and agree.mean() >= 0.90)}


def main() -> int:
    t = pd.read_feather(C.STRAT / "research" / "bear_anatomy" / "trades_anatomy.feather")
    t["open_date"] = pd.to_datetime(t["open_date"], utc=True)
    t["close_date"] = pd.to_datetime(t["close_date"], utc=True)
    p = paths(t)
    res, cal = [], None
    for L in LEVELS:
        r, lk = score(t, p, f"open{L:+.4f}", p["op"].to_numpy() * (1 + L))
        if L == 0.0025:
            cal = calibrate(t, lk)
        res.append(r)
    for m in ATR_MULTS:
        res.append(score(t, p, f"-{m}xATR", p["op"].to_numpy() * (1 - m * p["atr"].to_numpy()))[0])
    out = {"trigger": TRIGGER, "fee_side": FEE, "trades": len(t), "triggered": int(p["trig"].notna().sum()),
           "calibration": cal, "levels": res}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(cal))
    for r in res:
        print(f"{r['level']:>14} pass={r['screen_pass']!s:5} b25={r['b25_delta_usdt']:>8}  " + "  ".join(
            f"{e}: n={r[e]['locked']:>3} tp={r[e]['clipped_tp']:>3} lo={r[e]['capped_losers']:>3} "
            f"d={r[e]['delta_pp']:>7} (tp {r[e]['tp_cost_pp']:>7} lo {r[e]['loser_gain_pp']:>6})" for e in ("E0", "early", "late")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
