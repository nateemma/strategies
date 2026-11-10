"""050 R7: eigenvalues of the online full-dictionary K on the complex plane, with the unit circle and a time slider.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.koopman_dmd.unitcircle --pair SOL --days 14
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

import utils.KoopmanDMD as KD
import utils.StateFilters as SF
from research.koopman_dmd import common as C


def main(argv=None) -> int:
    import plotly.graph_objects as go

    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="SOL")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--every", type=int, default=4)
    a = ap.parse_args(argv)
    sc = json.loads(C.PARAMS.read_text())["pairs"][a.pair]
    d = C.load(a.pair)
    o, _ = KD.run(d["close"].to_numpy(float), d["volume"].to_numpy(float), SF.bar_index(d["date"]), sc, "full")
    n = a.days * 96
    idx = np.arange(len(d) - n, len(d), a.every)
    th = np.linspace(0, 2 * np.pi, 361)
    circle = go.Scatter(x=np.cos(th), y=np.sin(th), mode="lines", line={"color": "lightgray"}, name="unit circle")
    frames = []
    for i in idx:
        re, im = o["eig_re"][i], o["eig_im"][i]
        lab = f"{pd.Timestamp(d['date'].iloc[i]):%Y-%m-%d %H:%M}  rho {o['spectral_radius'][i]:.3f}"
        frames.append(go.Frame(name=lab, data=[circle, go.Scatter(x=re, y=im, mode="markers",
                                                                   marker={"size": 10, "color": "crimson"}, name="eigenvalues")]))
    fig = go.Figure(data=frames[0].data, frames=frames)
    fig.update_layout(title=f"050 online EDMD eigenvalues, {a.pair}, last {a.days} days (every {a.every} bars)",
                      xaxis={"range": [-1.2, 1.2], "scaleanchor": "y", "title": "Re λ"}, yaxis={"range": [-1.2, 1.2], "title": "Im λ"},
                      width=800, height=800,
                      sliders=[{"steps": [{"args": [[f.name], {"frame": {"duration": 0}, "mode": "immediate"}],
                                           "label": f.name[:16], "method": "animate"} for f in frames]}],
                      updatemenus=[{"type": "buttons", "buttons": [{"label": "play", "method": "animate",
                                                                    "args": [None, {"frame": {"duration": 60}}]}]}])
    out = C.RESULTS / f"unitcircle_{a.pair}.html"
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"written: {out} ({len(frames)} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
