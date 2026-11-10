"""049 screen (a), R4: whipsaw frontier at matched lag (claim 1) -> results/frontier.json, frontier.html.

Families smooth log close at nominal spans; fast = span s, slow = 8 s. Lag = median delay of each crossing to
the nearest same-direction crossing of a CENTRED SMA pair (evaluation-only reference) within +-96 bars; a false
crossing reverses within 16 bars. Claim 1 holds for a family if, at the EMA's lags for s in {6, 12, 24}, its
interpolated false-crossing rate is >= 10% (relative) below the EMA's, in every era.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nonlinear_noisy.frontier
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

import utils.StateFilters as SF
from research.nonlinear_noisy import common as C

SPANS = (4, 6, 8, 12, 16, 24, 32, 48)
SLOW_MULT = 8
MATCH_WIN = 96
FALSE_WIN = 16
CHECK_SPANS = (6, 12, 24)
MIN_GAIN = 0.10
START, END = pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2026-09-07", tz="UTC")
FAMILIES = ("ema", "kf_level", "kf_trend", "kf_robust", "kf_adaptive", "imm", "zlema")


def q_span(span, r):
    a = 2.0 / (span + 1.0)
    return a * a * r / (1.0 - a)


def smooth(family: str, z: np.ndarray, bars: np.ndarray, span: float, r: float) -> np.ndarray:
    q = q_span(span, r)
    if family == "ema":
        return pd.Series(z).ewm(span=span, adjust=False, ignore_na=True).mean().to_numpy()
    if family == "zlema":
        from research.crossing_voi.grammar import zlema
        return zlema(pd.Series(z), int(span)).to_numpy()
    if family == "kf_level":
        return SF.kf_local_level(z, bars, q, r)[0]["level"]
    kw = {"kf_robust": {"robust_c": 2.5}, "kf_adaptive": {"adapt_b": 0.01}}.get(family, {})
    if family in ("kf_trend", "kf_robust", "kf_adaptive"):
        return SF.kf_local_trend(z, bars, q, 1e-3 * q, r, **kw)[0]["level"]
    if family == "imm":
        return SF.imm_trend_chop(z, bars, r, q, 1e-3 * q, 1e-2 * q)[0]["level"]
    raise ValueError(family)


def crossings(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices and directions (+1 up, -1 down) of sign changes of g (finite pairs only)."""
    s = np.sign(g)
    ok = np.isfinite(g[1:]) & np.isfinite(g[:-1]) & (s[1:] != 0) & (s[:-1] != 0)
    idx = np.where(ok & (s[1:] != s[:-1]))[0] + 1
    return idx, s[idx].astype(int)


def score_crossings(idx, dirs, ref_idx, ref_dirs, valid) -> tuple[list, int, int]:
    """Lags of matched crossings, number of false crossings, total crossings (only where valid[idx])."""
    lags, false, total = [], 0, 0
    for k, (i, d) in enumerate(zip(idx, dirs)):
        if not valid[i]:
            continue
        total += 1
        if k + 1 < len(idx) and idx[k + 1] - i <= FALSE_WIN:
            false += 1
        m = ref_idx[(ref_dirs == d) & (np.abs(ref_idx - i) <= MATCH_WIN)]
        if len(m):
            lags.append(int(i - m[np.argmin(np.abs(m - i))]))
    return lags, false, total


def interp_false(curve: list[dict], lag: float) -> float | None:
    c = sorted((r["lag_median"], r["false_rate"]) for r in curve if r["lag_median"] is not None)
    xs = [a for a, _ in c]
    if not c or lag < xs[0] or lag > xs[-1]:
        return None
    return float(np.interp(lag, xs, [b for _, b in c]))


def main() -> int:
    rc = C.refuse()
    if rc:
        return rc
    t0 = time.time()
    P = json.loads(C.PARAMS.read_text())["pairs"]
    acc = {}
    for pair in C.ALTS:
        d = C.load(pair)
        d = d[d["date"] < END].reset_index(drop=True)
        z = np.log(d["close"].to_numpy(float))
        bars = SF.bar_index(d["date"])
        r = P[pair]["trend"]["r"]
        era = C.era_of_date(d["date"])
        inwin = np.array(d["date"] >= START, dtype=bool)
        inwin[:C.WARMUP] = False
        zs = pd.Series(z)
        for s in SPANS:
            ref = zs.rolling(s, center=True).mean() - zs.rolling(SLOW_MULT * s, center=True).mean()
            ri, rd = crossings(ref.to_numpy())
            for fam in FAMILIES:
                g = smooth(fam, z, bars, s, r) - smooth(fam, z, bars, SLOW_MULT * s, r)
                ci, cd = crossings(g)
                for e in C.ERAS:
                    lags, fa, tot = score_crossings(ci, cd, ri, rd, inwin & (era == e))
                    a = acc.setdefault((fam, s, e), [[], 0, 0])
                    a[0] += lags
                    a[1] += fa
                    a[2] += tot
        print(f"  {pair} {time.time() - t0:.0f}s", flush=True)
    rows = [{"family": f, "span": s, "era": e, "n_cross": a[2], "n_matched": len(a[0]),
             "lag_median": float(np.median(a[0])) if a[0] else None, "false_rate": a[1] / a[2] if a[2] else None}
            for (f, s, e), a in sorted(acc.items())]
    claim = {}
    for fam in FAMILIES[1:]:
        res = {}
        for e in C.ERAS:
            ema = {r["span"]: r for r in rows if r["family"] == "ema" and r["era"] == e}
            curve = [r for r in rows if r["family"] == fam and r["era"] == e]
            res[e] = {}
            for s in CHECK_SPANS:
                fe = interp_false(curve, ema[s]["lag_median"])
                rel = None if fe is None else (ema[s]["false_rate"] - fe) / ema[s]["false_rate"]
                res[e][str(s)] = {"ema_lag": ema[s]["lag_median"], "ema_false": round(ema[s]["false_rate"], 4),
                                  "family_false_at_lag": None if fe is None else round(fe, 4),
                                  "rel_reduction": None if rel is None else round(rel, 4)}
        ok = all(v["rel_reduction"] is not None and v["rel_reduction"] >= MIN_GAIN for e in res for v in res[e].values())
        claim[fam] = {"by_era": res, "holds": bool(ok)}
    out = {"rows": rows, "claim1": claim, "claim1_holds_any": any(v["holds"] for v in claim.values()),
           "wall_seconds": round(time.time() - t0)}
    C.write_json(C.RESULTS / "frontier.json", out)
    write_html(rows)
    print(f"frontier: claim 1 holds for {[f for f, v in claim.items() if v['holds']]}; {out['wall_seconds']}s")
    return 0


def write_html(rows: list[dict]) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=3, subplot_titles=list(C.ERAS), shared_yaxes=True)
    colors = dict(zip(FAMILIES, ("black", "gray", "royalblue", "crimson", "darkorange", "seagreen", "purple")))
    for j, e in enumerate(C.ERAS, 1):
        for fam in FAMILIES:
            rr = sorted((r for r in rows if r["family"] == fam and r["era"] == e), key=lambda r: r["span"])
            fig.add_trace(go.Scatter(x=[r["lag_median"] for r in rr], y=[r["false_rate"] for r in rr],
                                     mode="lines+markers", name=fam, legendgroup=fam, showlegend=j == 1,
                                     line={"color": colors[fam], "width": 3 if fam == "ema" else 1.5},
                                     text=[f"span {r['span']}/{SLOW_MULT * r['span']}, n {r['n_cross']}" for r in rr]),
                          row=1, col=j)
    fig.update_xaxes(title_text="median lag vs centred reference (bars)")
    fig.update_yaxes(title_text="false-crossing rate (reverses within 16 bars)", col=1)
    fig.update_layout(title="049 whipsaw frontier: fast/slow crossovers by smoother family (lower-left is better)",
                      height=560, width=1500)
    fig.write_html(C.RESULTS / "frontier.html", include_plotlyjs="cdn")


if __name__ == "__main__":
    sys.exit(main())
