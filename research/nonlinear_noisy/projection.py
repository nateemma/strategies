"""049 screen (b), R5: Kalman-projected crossings on 047's event rows (claim 2) -> results/projection.json.

Per pair and 047 series: the gap g = a - b, standardised by its causal EWM std (span 960, min 96), runs a
trend+accel Kalman filter (span-8 tuning, q_vel = 1e-2 q, q_acc = 1e-4 q, r = 1). The projected path
level + k vel + k^2 acc / 2 (k = 1..h) crossing zero in the event's direction = the predicted event.
BA on the book's trades per era vs 047's mechanical BA; 047's survivor scored with 047's forecast-split rule.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nonlinear_noisy.projection
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

import utils.StateFilters as SF
from research.crossing_voi import common as XC
from research.crossing_voi import grammar as G
from research.crossing_voi.events import pair_frame
from research.indicator_voi import stats as S
from research.indicator_voi.stage3 import score as split_score
from research.nonlinear_noisy import common as C

STD_SPAN, STD_MIN = 960, 96
PROJ_SPAN = 8
SURVIVOR = "fwr_p09|up|48"
BREAKEVEN = 0.666
MIN_ROW_SHARE = 0.60


def projected_bits(g: np.ndarray, bars: np.ndarray, pos: np.ndarray, h: int, direction: str) -> np.ndarray:
    sd = pd.Series(g).ewm(span=STD_SPAN, min_periods=STD_MIN, adjust=False, ignore_na=True).std().to_numpy()
    zs = g / sd
    a = 2.0 / (PROJ_SPAN + 1.0)
    q = a * a / (1.0 - a)
    o, _ = SF.kf_trend_accel(zs, bars, q, 1e-2 * q, 1e-4 * q, 1.0)
    lv, vv, ac = o["level"][pos], o["velocity"][pos], o["accel"][pos]
    k = np.arange(1, h + 1)
    path = lv[:, None] + vv[:, None] * k + 0.5 * ac[:, None] * k * k
    now = zs[pos]
    bad = ~np.isfinite(now) | ~np.isfinite(lv)
    if direction == "up":
        b = (now < 0) & (path >= 0).any(1)
    else:
        b = (now >= 0) & (path < 0).any(1)
    out = b.astype(np.int8)
    out[bad] = -1
    return out


def main() -> int:
    rc = C.refuse()
    if rc:
        return rc
    t0 = time.time()
    tr = pd.read_feather(C.TRADES)
    meta = json.loads(XC.EVENTS_META.read_text())["rows"]
    s0 = json.loads(XC.STAGE0.read_text())["rows"]
    s1 = json.loads(XC.STAGE1.read_text())
    ev = pd.read_feather(XC.EVENTS)
    keys = sorted(k for k, m in meta.items() if m["eligible"] and m["series"] not in (G.RANDOM,))
    era = tr["era"].to_numpy()
    preds = {k: np.full(len(tr), -1, np.int8) for k in keys}
    for pair, g_tr in tr.groupby("pair"):
        f = pair_frame(pair)
        d = pd.DatetimeIndex(f["date"])
        pos = d.get_indexer(pd.DatetimeIndex(pd.to_datetime(g_tr["t"], utc=True)))
        okp = pos >= 0
        bars = SF.bar_index(f["date"])
        for sid in sorted({k.split("|")[0] for k in keys}):
            g = G.series(f, sid)
            for k in [k for k in keys if k.startswith(sid + "|")]:
                _, dirn, h = k.split("|")
                b = np.full(len(g_tr), -1, np.int8)
                b[okp] = projected_bits(g, bars, pos[okp], int(h), dirn)
                preds[k][g_tr.index.to_numpy()] = b
        print(f"  {pair} {time.time() - t0:.0f}s", flush=True)
    rows, better = {}, {e: 0 for e in C.ERAS}
    n_cmp = {e: 0 for e in C.ERAS}
    for k in keys:
        truth = ev[k].to_numpy()
        ba = {}
        for e in C.ERAS:
            m = (era == e) & (truth >= 0) & (preds[k] >= 0)
            ba[e] = round(S.balanced_accuracy(truth[m], preds[k][m]), 4) if m.sum() > 20 else None
            mech = (s0.get(k, {}).get("ba_trade") or {}).get(e)
            if ba[e] is not None and mech is not None:
                n_cmp[e] += 1
                better[e] += ba[e] > mech
        rows[k] = {"ba_projection": ba, "ba_mech_047": (s0.get(k, {}) or {}).get("ba_trade")}
    share = {e: round(better[e] / n_cmp[e], 4) if n_cmp[e] else None for e in C.ERAS}
    net = tr["net5"].to_numpy(float)
    u = S.shift_u(C.N_SHIFTS, C.SEED)
    d_side = s1["rows"][SURVIVOR]["kept_side"]
    surv = split_score(net, era, preds[SURVIVOR], d_side, u)
    surv["ba"] = rows[SURVIVOR]["ba_projection"]
    surv["breakeven_ba"] = BREAKEVEN
    holds = bool(all(share[e] is not None and share[e] >= MIN_ROW_SHARE for e in C.ERAS) and surv["pass"])
    C.write_json(C.RESULTS / "projection.json", {"n_rows": len(keys), "share_rows_projection_better": share,
                                                  "survivor": {"key": SURVIVOR, **surv}, "claim2_holds": holds,
                                                  "wall_seconds": round(time.time() - t0), "rows": rows})
    print(f"projection: better than 047 mech on {share}; survivor BA {surv['ba']} pass {surv['pass']}; claim 2 holds {holds}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
