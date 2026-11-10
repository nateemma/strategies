"""049 EXPLORATORY (after the verdict, user request 2026-11-10): the whipsaw frontier of the Kalman local-trend
filter over its velocity-noise ratio kappa = q_vel / q_level in {1e-3 (the registered setting), 1e-2, 1e-1, 1},
with EMA as the reference. Same definitions as frontier.py (centred SMA reference, +-96 match, 16-bar false
window, spans x 8). It cannot change the registered verdict; it shows whether ANY kappa gets under the EMA curve.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nonlinear_noisy.frontier_kappa
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

import utils.StateFilters as SF
from research.nonlinear_noisy import common as C
from research.nonlinear_noisy.frontier import (CHECK_SPANS, END, MIN_GAIN, SLOW_MULT, SPANS, START, crossings,
                                               interp_false, q_span, score_crossings)

KAPPAS = (1e-3, 1e-2, 1e-1, 1.0)


def main() -> int:
    if C.busy():
        print(f"REFUSED: a freqtrade job is running: {C.busy()}")
        return 2
    t0 = time.time()
    P = json.loads(C.PARAMS.read_text())["pairs"]
    fams = ["ema"] + [f"kf_trend_k{k:g}" for k in KAPPAS]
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
            for fam in fams:
                if fam == "ema":
                    sm = lambda span: zs.ewm(span=span, adjust=False, ignore_na=True).mean().to_numpy()  # noqa: E731
                else:
                    k = float(fam.split("_k")[1])
                    sm = lambda span, k=k: SF.kf_local_trend(z, bars, q_span(span, r), k * q_span(span, r), r)[0]["level"]  # noqa: E731
                ci, cd = crossings(sm(s) - sm(SLOW_MULT * s))
                for e in C.ERAS:
                    lags, fa, tot = score_crossings(ci, cd, ri, rd, inwin & (era == e))
                    a = acc.setdefault((fam, s, e), [[], 0, 0])
                    a[0] += lags
                    a[1] += fa
                    a[2] += tot
        print(f"  {pair} {time.time() - t0:.0f}s", flush=True)
    rows = [{"family": f, "span": s, "era": e, "n_cross": a[2], "lag_median": float(np.median(a[0])) if a[0] else None,
             "false_rate": a[1] / a[2] if a[2] else None} for (f, s, e), a in sorted(acc.items())]
    res = {}
    for fam in fams[1:]:
        by = {}
        for e in C.ERAS:
            ema = {r["span"]: r for r in rows if r["family"] == "ema" and r["era"] == e}
            curve = [r for r in rows if r["family"] == fam and r["era"] == e]
            by[e] = {}
            for s in CHECK_SPANS:
                fe = interp_false(curve, ema[s]["lag_median"])
                by[e][str(s)] = None if fe is None else round((ema[s]["false_rate"] - fe) / ema[s]["false_rate"], 4)
        res[fam] = {"rel_reduction_at_ema_lags": by,
                    "would_pass": all(v is not None and v >= MIN_GAIN for e in by for v in by[e].values())}
    C.write_json(C.RESULTS / "frontier_kappa.json", {"exploratory": True, "kappas": list(KAPPAS), "rows": rows,
                                                      "summary": res, "wall_seconds": round(time.time() - t0)})
    write_html(rows, fams)
    print("kappa sweep:", {k: v["would_pass"] for k, v in res.items()})
    return 0


def write_html(rows, fams):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=3, subplot_titles=list(C.ERAS), shared_yaxes=True)
    colors = ["black", "#9ecae1", "#4292c6", "#08519c", "#08306b"]
    for j, e in enumerate(C.ERAS, 1):
        for fam, col in zip(fams, colors):
            rr = sorted((r for r in rows if r["family"] == fam and r["era"] == e), key=lambda r: r["span"])
            fig.add_trace(go.Scatter(x=[r["lag_median"] for r in rr], y=[r["false_rate"] for r in rr], mode="lines+markers",
                                     name=fam, legendgroup=fam, showlegend=j == 1,
                                     line={"color": col, "width": 3 if fam == "ema" else 1.8},
                                     text=[f"span {r['span']}/{SLOW_MULT * r['span']}" for r in rr]), row=1, col=j)
    fig.update_xaxes(title_text="median lag vs centred reference (bars)")
    fig.update_yaxes(title_text="false-crossing rate", col=1)
    fig.update_layout(title="049 EXPLORATORY: Kalman trend whipsaw frontier by velocity-noise ratio kappa (lower-left is better)",
                      height=560, width=1500)
    fig.write_html(C.RESULTS / "frontier_kappa.html", include_plotlyjs="cdn")


if __name__ == "__main__":
    sys.exit(main())
