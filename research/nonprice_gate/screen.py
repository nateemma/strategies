"""051 US2 + US3: pre-registered non-price gates and sizer splits on the width book's trades.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nonprice_gate.screen

Refuses unless preregistration.json is committed and clean, and while a freqtrade job runs. Rules: the
pre-registration's "rules" block (045 stage-3 every era, baselines, price-only bar, B25 false alarm, single
episode, coverage, controls; 047 stage-1 for the sizer view).
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from research.crossing_voi import stage1 as ST1
from research.indicator_voi import stats as S
from research.indicator_voi.stage3 import score
from research.nonlinear_noisy.tradeview import build as tradeview
from research.nonprice_gate import common as C
from research.nonprice_gate.dataset import RAW_COLS

COVERAGE_MIN = 0.95
SINGLE_SHARE = 0.60


def _cmp(x: np.ndarray, rule: str) -> np.ndarray:
    op, v = rule.split()
    v = 1 / 3 if v == "1/3" else float(v)
    return {">": x > v, ">=": x >= v, "<": x < v, "<=": x <= v}[op]


def gate_bit(x: np.ndarray, cut_when: str) -> np.ndarray:
    ok = np.isfinite(x)
    return np.where(ok, (~_cmp(np.where(ok, x, 0.0), cut_when)).astype(np.int8), -1).astype(np.int8)


def composite(at: pd.DataFrame, comp: dict) -> np.ndarray:
    parts = np.column_stack([s * (2.0 * at[c].to_numpy(float) - 1.0) for c, s in comp.items()])
    n = np.isfinite(parts).sum(1)
    with np.errstate(invalid="ignore"):
        m = np.nanmean(np.where(np.isfinite(parts), parts, np.nan), axis=1)
    return np.where(n >= 4, m, np.nan)


def months(tr: pd.DataFrame, bit: np.ndarray) -> dict:
    e0 = (tr["era"] == "E0").to_numpy()
    cut = e0 & (bit == 0)
    m = pd.to_datetime(tr["t"], utc=True).dt.strftime("%Y-%m").to_numpy()
    net = tr["net5"].to_numpy(float)
    out = {mm: {"n": int((e0 & (m == mm)).sum()),
                "kept_share": round(float((bit[e0 & (m == mm)] == 1).mean()), 3) if (e0 & (m == mm)).any() else None,
                "loss_avoided": round(float(-net[cut & (m == mm)].sum()), 2)}
           for mm in sorted(set(m[e0]))}
    pos = [v["loss_avoided"] for v in out.values() if v["loss_avoided"] > 0]
    top = max(pos) / sum(pos) if pos else None
    return {"by_month": out, "top_month_share": round(top, 3) if top is not None else None,
            "single_episode": bool(top is not None and top > SINGLE_SHARE)}


def row(tr, bit, u, b25) -> dict:
    era, net = tr["era"].to_numpy(), tr["net5"].to_numpy(float)
    r = score(net, era, bit, 1, u)
    r["coverage"] = {e: round(float((bit[era == e] >= 0).mean()), 4) for e in C.ERAS}
    r["excluded"] = bool(min(r["coverage"].values()) < COVERAGE_MIN)
    r["kept_share"] = {e: round(float((bit[(era == e) & (bit >= 0)] == 1).mean()), 4)
                       if ((era == e) & (bit >= 0)).any() else None for e in C.ERAS}
    cut = bit == 0
    r["e0_loss_avoided_usdt"] = round(float(-net[cut & (era == "E0")].sum()), 2)
    r["gain_forgone_2023_26_usdt"] = round(float(net[cut & (era != "E0")].sum()), 2)
    r["b25_cut_n"] = int((cut & b25).sum())
    r["b25_forgone_usdt"] = round(float(net[cut & b25].sum()), 2)
    r["false_alarm"] = bool(r["b25_forgone_usdt"] > 0)
    r["months_2022"] = months(tr, bit)
    return r


def main() -> int:
    rc = C.refuse()
    if rc:
        return rc
    t0 = time.time()
    pre = json.loads(C.PREREG.read_text())
    tr = pd.read_feather(C.TRADES)
    reg = pd.read_feather(C.REGIME).set_index("date")
    sig = pd.DatetimeIndex(pd.to_datetime(tr["t"], utc=True))
    at = reg.reindex(sig).reset_index(drop=True)
    q = tradeview(tr)
    era, net, fwd = tr["era"].to_numpy(), tr["net5"].to_numpy(float), tr["fwd_ret"].to_numpy(float)
    b25 = ((sig >= C.B25[0]) & (sig < C.B25[1]))
    u = S.shift_u(C.N_SHIFTS, C.SEED)

    # instrument liveness (controls) first
    med = pd.Series(fwd).groupby(era).transform("median").to_numpy()
    ctl_fwd = np.where(np.isfinite(fwd), (fwd > med).astype(np.int8), -1).astype(np.int8)
    ctl_rnd = (np.random.default_rng(5100).random(len(tr)) < 0.8).astype(np.int8)
    ctl = {"ctl_fwd": score(net, era, ctl_fwd, 1, u), "ctl_random": score(net, era, ctl_rnd, 1, u)}
    ok = bool(ctl["ctl_fwd"]["pass"] and not ctl["ctl_random"]["pass"])
    out = {"instrument": {"ok": ok, **ctl}, "n_trades": int(len(tr)), "b25_trades": int(b25.sum()),
           "b25_book_net_usdt": round(float(net[b25].sum()), 2)}
    if not ok:
        out["verdict"] = "INSTRUMENT_FAILED"
        C.write_json(C.RESULTS / "screen.json", out)
        print("INSTRUMENT_FAILED", {k: v["pass"] for k, v in ctl.items()})
        return 1

    # baselines (049) on the same trades
    atr, dd = q["btc_atr_pct_roll"].to_numpy(float), q["btc_drawdown_ratio"].to_numpy(float)
    base = {"B1_btc_atr_low": np.where(np.isfinite(atr), (atr < q.attrs["btc_atr_2021_median"]).astype(np.int8), -1),
            "B2_btc_no_drawdown": np.where(np.isfinite(dd), (dd >= 0.9).astype(np.int8), -1)}
    rows = {k: row(tr, b.astype(np.int8), u, b25) for k, b in base.items()}
    bar = max(max(r["gain"]["E0"] for r in rows.values()), pre["rules"]["price_only_bar"]["value_usdt_per_trade"])

    bits, cols = {}, {}
    for g, spec in pre["gates"].items():
        x = at[spec["column"]].to_numpy(float)
        bits[g], cols[g] = gate_bit(x, spec["cut_when"]), x
        opp = np.where(bits[g] >= 0, 1 - bits[g], -1).astype(np.int8)
        rows[g] = row(tr, bits[g], u, b25)
        rows[g]["opposite_sign_descriptive"] = {k: score(net, era, opp, 1, u)[k] for k in ("gain", "null_p95", "pass")}
    cp = pre["composite"]
    x = composite(at, cp["components"])
    bits[cp["id"]], cols[cp["id"]] = gate_bit(x, cp["cut_when"]), x
    rows[cp["id"]] = row(tr, bits[cp["id"]], u, b25)

    for g, r in rows.items():
        r["beats_bar_e0"] = bool(not g.startswith("B") and np.isfinite(r["gain"]["E0"]) and r["gain"]["E0"] > bar)
        r["candidate"] = bool(r["pass"] and not r["excluded"] and not r["false_alarm"]
                              and not r["months_2022"]["single_episode"] and r["beats_bar_e0"])
        if r["pass"] and g in cols:
            ok_ = np.isfinite(cols[g])
            r["overlap"] = {"spearman_btc_atr": round(float(pd.Series(cols[g][ok_]).corr(pd.Series(atr[ok_]), "spearman")), 3),
                            "spearman_btc_dd": round(float(pd.Series(cols[g][ok_]).corr(pd.Series(dd[ok_]), "spearman")), 3)}
            e0 = (era == "E0") & np.isfinite(atr) & (bits[g] >= 0)
            terc = pd.qcut(atr[e0], 3, labels=False)
            r["overlap"]["e0_gain_by_btc_atr_tercile"] = [round(S.gain(net[e0][terc == k], bits[g][e0][terc == k] == 1), 3)
                                                         for k in range(3)]

    sizer = {}
    for c in RAW_COLS:
        z = at[f"{c}_z90"].to_numpy(float)
        b = np.where(np.isfinite(z), (z > 0).astype(np.int8), -1).astype(np.int8)
        sizer[c] = ST1.score(b, fwd, era, net, tr["net15"].to_numpy(float), u)
        sizer[c]["coverage"] = {e: round(float((b[era == e] >= 0).mean()), 4) for e in C.ERAS}

    cands = [g for g, r in rows.items() if r["candidate"]]
    out.update({"bar_e0_gain": round(bar, 4), "rows": rows, "sizer": sizer, "candidates": cands,
                "sizer_passes": [c for c, r in sizer.items() if r["pass"]],
                "chance_passes_expected": round(13 * 0.05 ** 3, 4),
                "verdict": "CANDIDATES" if cands else "NO_CANDIDATE", "wall_seconds": round(time.time() - t0)})
    C.write_json(C.RESULTS / "screen.json", out)
    print(f"screen: {out['verdict']} {cands}; pass {[g for g, r in rows.items() if r['pass']]}; "
          f"sizer {out['sizer_passes']}; {out['wall_seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
