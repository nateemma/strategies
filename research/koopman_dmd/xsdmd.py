"""050 ADDENDUM (user, 2026-11-10): cross-sectional DMD after Mann & Kutz (2016), on 15m, 4h and daily bars.
Rule: preregistration_xsdmd.json (committed before this ran).

State = log prices of the assets with complete data over the window (rows = assets, columns = time). Exact DMD over
a sliding window of m bars: SVD of X1 (rank K = min(N, m-1), dropping singular values < 1e-10 s0), A~ = U* X2 V S^-1,
A~ y = mu y, Psi = U y, b = Psi^+ x_t; predicted log change of asset i over l bars:
    d_i = Re sum_k b_k Psi_k[i] (mu_k^l - 1)          (direction lives in b_k Psi_k, not in mu alone)

S1 standalone long-only: decide every l bars (non-overlapping); hold, equal-weight, the assets with d_i > 0; cost =
   15 bp x sum |w_new - w_old| per decision. Fixed (m, l) grid per bar size, plus the walk-forward 'hot-spot' rule
   (per l: at each decision use the m with the best directional hit rate over the previous 100 decisions; trade only
   if the mean hit rate of it and its grid neighbours > 0.53, else cash). The same selection applied to momentum
   (d_i = the last m-bar log return) is the comparator; equal-weight buy-and-hold is context.
S2 15m width-book filter: at each trade's signal bar, d for the trade's pair (m in {96, 384, 960}, l in {16, 48})
   as a gate (keep d > 0; 045 stage 3) and as a quantity (047 stage 1).
S3 regime gate (user, 2026-11-10): at each width-book trade, the DMD of the last COMPLETED daily / 4h bar before the
   signal bar; gate ON if the market prediction mean_i d_i > 0 ('mkt') or the trade's own pair d > 0 ('own'); daily
   (m, l) in {(8,3), (11,5), (20,5)}, 4h in {(24,3), (42,6)}; 045 stage 3 side ON every era AND E0 gain > 049's best
   baseline E0 gain.
D  diagnostics: share of |d| from the market mode (the mode whose Psi is most aligned with the all-ones vector);
   sign agreement of DMD with momentum; 15m S1 without the thin pairs AAVE, DOT, BCH.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.koopman_dmd.xsdmd
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from research.koopman_dmd import common as C
from research.leak_oracle import common as LC

PREREG = C.HERE / "preregistration_xsdmd.json"
OUT = C.RESULTS / "xsdmd.json"
START, END = pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2026-09-07", tz="UTC")
GRID = {"15m": {"m": (16, 32, 64, 96, 192, 384, 960), "l": (4, 16, 48, 96)},
        "4h": {"m": (6, 12, 24, 42, 60, 90), "l": (1, 3, 6, 12)},
        "1d": {"m": (3, 5, 8, 11, 15, 20, 25), "l": (1, 2, 3, 5, 10)}}
COST_SIDE = 0.0015
HOT_LOOKBACK, HOT_MIN = 100, 0.53
THIN = ("AAVE", "DOT", "BCH")
FILTER_CFG = [(m, l) for m in (96, 384, 960) for l in (16, 48)]
REGIME_CFG = {"1d": ((8, 3), (11, 5), (20, 5)), "4h": ((24, 3), (42, 6))}
BAR_LEN = {"1d": pd.Timedelta(days=1), "4h": pd.Timedelta(hours=4)}


def panel(bar: str, exclude=()) -> pd.DataFrame:
    cols = {}
    for p in C.PAIRS:
        if p in exclude:
            continue
        d = C.load(p)
        cols[p] = pd.Series(np.log(d["close"].to_numpy(float)), index=pd.DatetimeIndex(d["date"]))
    df = pd.DataFrame(cols)
    df = df[(df.index >= START - pd.Timedelta(days=40)) & (df.index < END)]
    if bar != "15m":
        df = df.resample("4h" if bar == "4h" else "1D").last()
    return df


def dmd_predict(W: np.ndarray, l: int):
    """W: (N, m) log prices, no NaN. Returns (d (N,), market_share)."""
    X1, X2 = W[:, :-1], W[:, 1:]
    U, s, Vh = np.linalg.svd(X1, full_matrices=False)
    k = int((s > 1e-10 * s[0]).sum()) if s[0] > 0 else 0
    if k == 0:
        return np.full(W.shape[0], np.nan), np.nan
    U, s, V = U[:, :k], s[:k], Vh[:k].conj().T
    At = U.conj().T @ X2 @ V / s
    mu, Y = np.linalg.eig(At)
    Psi = U @ Y
    b = np.linalg.lstsq(Psi, W[:, -1].astype(complex), rcond=None)[0]
    contrib = (b * (mu ** l - 1))[None, :] * Psi          # (N, k)
    d = contrib.sum(1).real
    ones = np.ones(W.shape[0]) / np.sqrt(W.shape[0])
    align = np.abs(ones @ Psi) / np.linalg.norm(Psi, axis=0)
    km = int(np.argmax(align))
    tot = np.abs(contrib.real).sum()
    share = float(np.abs(contrib[:, km].real).sum() / tot) if tot > 0 else np.nan
    return d, share


def _era(ts) -> str:
    return "E0" if ts < pd.Timestamp("2023-01-01", tz="UTC") else ("early" if ts < pd.Timestamp("2024-12-21", tz="UTC") else "late")


def standalone(P: pd.DataFrame, bar: str) -> dict:
    """Per l: per m, the decision series (predicted signs per asset, realised l-bar returns), for DMD and momentum."""
    X = P.to_numpy(float)
    T = len(P)
    idx = P.index
    first = int(np.searchsorted(idx, START))
    res = {}
    for l in GRID[bar]["l"]:
        dec = list(range(first, T - l, l))
        rec = {m: {"dmd": [], "mom": []} for m in GRID[bar]["m"]}
        for t in dec:
            fut = X[t + l] - X[t]
            for m in GRID[bar]["m"]:
                if t - m + 1 < 0:
                    for key in ("dmd", "mom"):
                        rec[m][key].append(None)
                    continue
                W = X[t - m + 1:t + 1]
                ok = ~np.isnan(W).any(0) & ~np.isnan(fut)
                if ok.sum() < 3:
                    for key in ("dmd", "mom"):
                        rec[m][key].append(None)
                    continue
                d, sh = dmd_predict(W[:, ok].T, l)
                mom = W[-1, ok] - W[0, ok]
                for key, sig in (("dmd", d), ("mom", mom)):
                    rec[m][key].append({"assets": np.where(ok)[0], "sig": sig, "fut": fut[ok], "share": sh if key == "dmd" else None})
        res[l] = {"dec": [idx[t] for t in dec], "rec": rec}
    return res


def evaluate(res: dict, bar: str, n_assets: int) -> dict:
    out = {}
    for l, R in res.items():
        dates = R["dec"]
        eras = [_era(d) for d in dates]
        cells, hits = {}, {}
        for m, rr in R["rec"].items():
            for key in ("dmd", "mom"):
                net, w_prev, hit = [], np.zeros(n_assets), []
                for r in rr[key]:
                    w = np.zeros(n_assets)
                    if r is None:
                        net.append(np.nan); hit.append(np.nan)
                        continue
                    up = r["sig"] > 0
                    if up.any():
                        w[r["assets"][up]] = 1.0 / up.sum()
                    gross = float((w[r["assets"]] * r["fut"]).sum())
                    net.append(gross - COST_SIDE * np.abs(w - w_prev).sum())
                    w_prev = w
                    hit.append(float(np.mean(np.sign(r["sig"]) == np.sign(r["fut"]))))
                cells[(key, m)], hits[(key, m)] = np.array(net), np.array(hit)
        ms = list(GRID[bar]["m"])
        adaptive = {}
        for key in ("dmd", "mom"):
            net, w_prev = [], np.zeros(n_assets)
            H = np.vstack([hits[(key, m)] for m in ms])           # (nm, ndec)
            for j in range(len(dates)):
                lo = max(0, j - HOT_LOOKBACK)
                if j - lo < 20:
                    net.append(np.nan)
                    continue
                past = np.nanmean(H[:, lo:j], axis=1)
                if np.isnan(past).all():
                    net.append(np.nan); continue
                i = int(np.nanargmax(past))
                nb = np.nanmean(past[max(0, i - 1):i + 2])
                r = R["rec"][ms[i]][key][j]
                w = np.zeros(n_assets)
                if nb > HOT_MIN and r is not None:
                    up = r["sig"] > 0
                    if up.any():
                        w[r["assets"][up]] = 1.0 / up.sum()
                    gross = float((w[r["assets"]] * r["fut"]).sum())
                else:
                    gross = 0.0
                net.append(gross - COST_SIDE * np.abs(w - w_prev).sum())
                w_prev = w
            adaptive[key] = np.array(net)
        bh = []
        for j in range(len(dates)):
            r = R["rec"][ms[0]]["mom"][j]
            bh.append(float(np.mean(r["fut"])) if r is not None else np.nan)
        bh = np.array(bh)

        def per_era(x):
            return {e: round(float(np.nansum(x[np.array(eras) == e])), 4) for e in C.ERAS}
        row = {"cells": {f"{k}|{m}": {"net": per_era(v), "hit": {e: round(float(np.nanmean(hits[(k, m)][np.array(eras) == e])), 4) for e in C.ERAS}}
                         for (k, m), v in cells.items()},
               "adaptive": {k: per_era(v) for k, v in adaptive.items()}, "buy_hold": per_era(bh),
               "n_decisions": len(dates)}
        sh = [r["share"] for m in ms for r in R["rec"][m]["dmd"] if r is not None and r["share"] is not None and np.isfinite(r["share"])]
        agree = [float(np.mean(np.sign(R["rec"][m]["dmd"][j]["sig"]) == np.sign(R["rec"][m]["mom"][j]["sig"])))
                 for m in ms for j in range(len(dates)) if R["rec"][m]["dmd"][j] is not None]
        row["diag"] = {"market_mode_share_median": round(float(np.median(sh)), 4) if sh else None,
                       "sign_agreement_with_momentum": round(float(np.mean(agree)), 4) if agree else None}
        a, mo = row["adaptive"]["dmd"], row["adaptive"]["mom"]
        row["pass"] = bool(all(a[e] > 0 and a[e] > mo[e] for e in C.ERAS))
        out[str(l)] = row
    return out


def width_filter(P15: pd.DataFrame) -> dict:
    from research.crossing_voi.stage1 import score as s1
    from research.indicator_voi import stats as S
    from research.indicator_voi.stage3 import score as s3
    from research.nonlinear_noisy.quantities import median_bit
    tr = pd.read_feather(C.TRADES)
    X = P15.to_numpy(float)
    pos = P15.index.get_indexer(pd.DatetimeIndex(pd.to_datetime(tr["t"], utc=True)))
    col = {p: i for i, p in enumerate(P15.columns)}
    era, n5, n15 = tr["era"].to_numpy(), tr["net5"].to_numpy(float), tr["net15"].to_numpy(float)
    fwd = tr["fwd_ret"].to_numpy(float)
    u = S.shift_u(C.N_SHIFTS, C.SEED)
    base = json.loads((C.STRAT / "research" / "nonlinear_noisy" / "results" / "gates.json").read_text())["baseline_e0_gain"]
    out = {}
    for m, l in FILTER_CFG:
        d = np.full(len(tr), np.nan)
        for j, (t, pair) in enumerate(zip(pos, tr["pair"])):
            if t - m + 1 < 0 or t < 0:
                continue
            W = X[t - m + 1:t + 1]
            ok = ~np.isnan(W).any(0)
            i = col[pair.split("/")[0]]
            if not ok[i] or ok.sum() < 3:
                continue
            dd, _ = dmd_predict(W[:, ok].T, l)
            d[j] = dd[np.where(ok)[0].tolist().index(i)]
        gate = np.where(np.isfinite(d), (d > 0).astype(np.int8), -1).astype(np.int8)
        g = s3(n5, era, gate, 1, u)
        g["kept_share"] = {e: round(float((gate[(gate >= 0) & (era == e)] == 1).mean()), 4) for e in C.ERAS}
        g["candidate"] = bool(g["pass"] and g["gain"]["E0"] > base)
        q = s1(median_bit(d), fwd, era, n5, n15, u)
        out[f"m{m}_l{l}"] = {"gate": g, "quantity": {k: q[k] for k in ("kept_side", "gain", "sgain", "p99_raw", "p99_strat", "pass_raw", "pass")}}
    return out


def regime_gates() -> dict:
    from research.indicator_voi import stats as S
    from research.indicator_voi.stage3 import score as s3
    tr = pd.read_feather(C.TRADES)
    era, n5 = tr["era"].to_numpy(), tr["net5"].to_numpy(float)
    t_sig = pd.DatetimeIndex(pd.to_datetime(tr["t"], utc=True))
    u = S.shift_u(C.N_SHIFTS, C.SEED)
    base = json.loads((C.STRAT / "research" / "nonlinear_noisy" / "results" / "gates.json").read_text())["baseline_e0_gain"]
    out = {}
    for bar, cfgs in REGIME_CFG.items():
        P = panel(bar)
        X = P.to_numpy(float)
        col = {p: i for i, p in enumerate(P.columns)}
        # the last completed bar before the signal bar: label L with L + bar_len <= t
        last = np.searchsorted(P.index + BAR_LEN[bar], t_sig, side="right") - 1
        for m, l in cfgs:
            cache = {}
            mk, own = np.full(len(tr), np.nan), np.full(len(tr), np.nan)
            for j, (t, pair) in enumerate(zip(last, tr["pair"])):
                if t - m + 1 < 0:
                    continue
                if t not in cache:
                    W = X[t - m + 1:t + 1]
                    ok = ~np.isnan(W).any(0)
                    cache[t] = (dmd_predict(W[:, ok].T, l)[0], np.where(ok)[0]) if ok.sum() >= 3 else (None, None)
                d, okc = cache[t]
                if d is None:
                    continue
                mk[j] = float(np.mean(d))
                i = col[pair.split("/")[0]]
                if i in okc:
                    own[j] = d[list(okc).index(i)]
            for tag, v in (("mkt", mk), ("own", own)):
                gate = np.where(np.isfinite(v), (v > 0).astype(np.int8), -1).astype(np.int8)
                g = s3(n5, era, gate, 1, u)
                mm = gate >= 0
                g["kept_share"] = {e: round(float((gate[mm & (era == e)] == 1).mean()), 4) if (mm & (era == e)).any() else None for e in C.ERAS}
                excl = mm & (gate == 0)
                g["e0_loss_avoided_usdt"] = round(float(-n5[excl & (era == "E0")].sum()), 2)
                g["gain_forgone_2023_26_usdt"] = round(float(n5[excl & (era != "E0")].sum()), 2)
                g["candidate"] = bool(g["pass"] and g["gain"]["E0"] > base)
                out[f"{bar}_m{m}_l{l}_{tag}"] = g
    return out


def main() -> int:
    bad = LC.refusals([], prereg=PREREG) + ([f"busy: {C.busy()}"] if C.busy() else [])
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    t0 = time.time()
    out = {"rule_commit": LC._git("log", "-1", "--format=%H", "--", str(PREREG.relative_to(C.STRAT))), "standalone": {}}
    for bar in ("1d", "4h", "15m"):
        P = panel(bar)
        out["standalone"][bar] = evaluate(standalone(P, bar), bar, P.shape[1])
        print(f"  {bar} done {time.time() - t0:.0f}s", flush=True)
        if bar == "15m":
            out["width_filter"] = width_filter(P)
            Pt = panel("15m", exclude=THIN)
            out["standalone"]["15m_no_thin"] = evaluate(standalone(Pt, "15m"), "15m", Pt.shape[1])
    out["regime_gates"] = regime_gates()
    out["s3_pass"] = [k for k, r in out["regime_gates"].items() if r["candidate"]]
    out["s1_pass"] = [f"{b}|l{l}" for b, rows in out["standalone"].items() for l, r in rows.items() if r["pass"]]
    out["s2_pass"] = [k for k, r in out["width_filter"].items() if r["gate"]["candidate"] or r["quantity"]["pass"]]
    out["wall_seconds"] = round(time.time() - t0)
    C.write_json(OUT, out)
    print(f"xsdmd: S1 pass {out['s1_pass']}; S2 pass {out['s2_pass']}; S3 pass {out['s3_pass']}; {out['wall_seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
