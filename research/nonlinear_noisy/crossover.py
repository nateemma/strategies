"""049 ADDENDUM (user, 2026-11-10: "yes, do the offline screen"): do EARLIER crossovers pay?
Rule: preregistration_crossover.json (committed before this ran). Families: EMA, Kalman local trend at
kappa = q_vel/q_level in {1e-3, 1e-2, 1e-1}, ZLEMA; fast span s vs slow 8 s.

S1 crossover trading (all bars 2022-01-01..2026-09-06, 10 alts): long from the next bar's open after an up-cross to
   the next bar's open after the down-cross; 30 bp round trip. Per era: mean over pairs of the summed net log
   return. A family/span passes if its net > 0 in every era AND > the net of the EMA with the SAME false-crossing
   rate (EMA spans 4..96, net interpolated on false rate) in every era.
S2 width-book splits (047 stage-1 rule): bits at the signal bar: fast > slow ("state"), up-cross within the last 16
   bars ("recent").
S3 gate (045 stage-3 rule, side ON): state bit as a gate.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nonlinear_noisy.crossover
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

import utils.StateFilters as SF
from research.crossing_voi.grammar import zlema
from research.crossing_voi.stage1 import score as s1_score
from research.indicator_voi import stats as S
from research.indicator_voi.stage3 import score as s3_score
from research.leak_oracle import common as LC
from research.nonlinear_noisy import common as C
from research.nonlinear_noisy.frontier import END, FALSE_WIN, SLOW_MULT, START, q_span

PREREG = C.HERE / "preregistration_crossover.json"
OUT = C.RESULTS / "crossover.json"
FAMILIES = ("ema", "kf_k0.001", "kf_k0.01", "kf_k0.1", "zlema")
CHECK_SPANS = (12, 24, 48)
EMA_GRID = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96)
COST = 0.003            # 30 bp round trip (log)
RECENT = 16


def smooth(fam: str, z: np.ndarray, zs: pd.Series, bars, span: int, r: float) -> np.ndarray:
    if fam == "ema":
        return zs.ewm(span=span, adjust=False, ignore_na=True).mean().to_numpy()
    if fam == "zlema":
        return zlema(zs, span).to_numpy()
    k = float(fam.split("_k")[1])
    q = q_span(span, r)
    return SF.kf_local_trend(z, bars, q, k * q, r)[0]["level"]


def diff_series(fam, z, zs, bars, s, r):
    return smooth(fam, z, zs, bars, s, r) - smooth(fam, z, zs, bars, SLOW_MULT * s, r)


def trade_crossovers(g: np.ndarray, op: np.ndarray, era: np.ndarray, valid: np.ndarray) -> dict:
    """Long from open[i+1] after an up-cross at i to open[j+1] after the next down-cross at j."""
    s = np.sign(g)
    up = np.where((s[1:] > 0) & (s[:-1] < 0))[0] + 1
    dn = np.where((s[1:] < 0) & (s[:-1] > 0))[0] + 1
    res = {e: [] for e in C.ERAS}
    false = {e: [0, 0] for e in C.ERAS}
    allx = np.sort(np.r_[up, dn])
    for k, i in enumerate(allx):
        if valid[i]:
            false[era[i]][1] += 1
            if k + 1 < len(allx) and allx[k + 1] - i <= FALSE_WIN:
                false[era[i]][0] += 1
    j = 0
    for i in up:
        if not valid[i] or i + 1 >= len(op):
            continue
        while j < len(dn) and dn[j] <= i:
            j += 1
        if j >= len(dn) or dn[j] + 1 >= len(op):
            break
        res[era[i]].append(np.log(op[dn[j] + 1] / op[i + 1]) - COST)
    return {"net": {e: float(np.sum(v)) for e, v in res.items()}, "n": {e: len(v) for e, v in res.items()},
            "win": {e: float(np.mean(np.array(v) > 0)) if v else None for e, v in res.items()},
            "false": false}


def main() -> int:
    bad = LC.refusals([], prereg=PREREG) + ([f"busy: {C.busy()}"] if C.busy() else [])
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    t0 = time.time()
    P = json.loads(C.PARAMS.read_text())["pairs"]
    tr = pd.read_feather(C.TRADES)
    configs = [(f, s) for f in FAMILIES for s in (EMA_GRID if f == "ema" else CHECK_SPANS)]
    agg = {c: {"net": {e: [] for e in C.ERAS}, "n": {e: 0 for e in C.ERAS}, "false": {e: [0, 0] for e in C.ERAS}} for c in configs}
    bh = {e: [] for e in C.ERAS}
    state_bits = {(f, s): np.full(len(tr), -1, np.int8) for f in FAMILIES for s in CHECK_SPANS}
    recent_bits = {(f, s): np.full(len(tr), -1, np.int8) for f in FAMILIES for s in CHECK_SPANS}
    for pair in C.ALTS:
        d = C.load(pair)
        d = d[d["date"] < END].reset_index(drop=True)
        z = np.log(d["close"].to_numpy(float))
        zs = pd.Series(z)
        op = d["open"].to_numpy(float)
        bars = SF.bar_index(d["date"])
        r = P[pair]["trend"]["r"]
        era = C.era_of_date(d["date"])
        valid = np.array(d["date"] >= START, dtype=bool)
        valid[:C.WARMUP] = False
        for e in C.ERAS:
            m = np.where(valid & (era == e))[0]
            if len(m) > 1:
                bh[e].append(float(z[m[-1]] - z[m[0]]))
        g_tr = tr[tr["pair"] == f"{pair}/USDT"]
        pos = pd.DatetimeIndex(d["date"]).get_indexer(pd.DatetimeIndex(pd.to_datetime(g_tr["t"], utc=True)))
        okp = pos >= C.WARMUP
        for (f, s) in configs:
            g = diff_series(f, z, zs, bars, s, r)
            t = trade_crossovers(g, op, era, valid)
            a = agg[(f, s)]
            for e in C.ERAS:
                a["net"][e].append(t["net"][e])
                a["n"][e] += t["n"][e]
                a["false"][e][0] += t["false"][e][0]
                a["false"][e][1] += t["false"][e][1]
            if s in CHECK_SPANS:
                st = np.full(len(g_tr), -1, np.int8)
                rc = np.full(len(g_tr), -1, np.int8)
                pp = pos[okp]
                st[okp] = (g[pp] > 0).astype(np.int8)
                sg = np.sign(g)
                upx = np.r_[False, (sg[1:] > 0) & (sg[:-1] < 0)]
                cu = np.cumsum(upx)
                rc[okp] = ((cu[pp] - cu[np.maximum(pp - RECENT, 0)]) > 0).astype(np.int8)
                state_bits[(f, s)][g_tr.index.to_numpy()] = st
                recent_bits[(f, s)][g_tr.index.to_numpy()] = rc
        print(f"  {pair} {time.time() - t0:.0f}s", flush=True)
    s1 = {}
    for c, a in agg.items():
        s1[f"{c[0]}|{c[1]}"] = {"net": {e: round(float(np.mean(a["net"][e])), 5) for e in C.ERAS},
                                "n": a["n"], "false_rate": {e: round(a["false"][e][0] / a["false"][e][1], 4) if a["false"][e][1] else None for e in C.ERAS}}
    ema_rows = {s: s1[f"ema|{s}"] for s in EMA_GRID}
    for f in FAMILIES:
        for s in CHECK_SPANS:
            row = s1[f"{f}|{s}"]
            comp, ok = {}, True
            for e in C.ERAS:
                xs = sorted((ema_rows[k]["false_rate"][e], ema_rows[k]["net"][e]) for k in EMA_GRID)
                fr = row["false_rate"][e]
                inside = xs[0][0] <= fr <= xs[-1][0]
                en = float(np.interp(fr, [x for x, _ in xs], [y for _, y in xs])) if inside else None
                comp[e] = None if en is None else round(en, 5)
                ok &= en is not None and row["net"][e] > 0 and row["net"][e] > en
            row["ema_equal_whipsaw_net"] = comp
            row["pass"] = bool(ok) if f != "ema" else None
    era_a, n5, n15 = tr["era"].to_numpy(), tr["net5"].to_numpy(float), tr["net15"].to_numpy(float)
    fwd = tr["fwd_ret"].to_numpy(float)
    u = S.shift_u(C.N_SHIFTS, C.SEED)
    s2, s3 = {}, {}
    for (f, s), b in state_bits.items():
        for name, bits in (("state", b), ("recent", recent_bits[(f, s)])):
            r_ = s1_score(bits, fwd, era_a, n5, n15, u)
            s2[f"{f}|{s}|{name}"] = {k: r_[k] for k in ("kept_side", "gain", "sgain", "p99_raw", "p99_strat", "pass_raw", "pass")}
        g3 = s3_score(n5, era_a, b, 1, u)
        g3["kept_share"] = {e: round(float((b[(b >= 0) & (era_a == e)] == 1).mean()), 4) for e in C.ERAS}
        s3[f"{f}|{s}"] = g3
    out = {"buy_and_hold_mean_log_return": {e: round(float(np.mean(v)), 5) for e, v in bh.items()},
           "s1_trading": s1, "s1_pass": [k for k, v in s1.items() if v.get("pass")],
           "s2_splits": s2, "s2_pass": [k for k, v in s2.items() if v["pass"]],
           "s3_gates": s3, "s3_pass": [k for k, v in s3.items() if v["pass"]],
           "rule_commit": LC._git("log", "-1", "--format=%H", "--", str(PREREG.relative_to(C.STRAT))),
           "wall_seconds": round(time.time() - t0)}
    C.write_json(OUT, out)
    print(f"crossover: S1 pass {out['s1_pass']}; S2 pass {out['s2_pass']}; S3 pass {out['s3_pass']}; {out['wall_seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
