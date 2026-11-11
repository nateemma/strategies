"""053: historical screen (H1 separation, H2 gate) and forward status, per preregistration.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_gate.screen [--forward]

Refuses unless preregistration.json is committed and unchanged. -> results/hist_screen.json, results/forward.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.depth_gate import common as C

ERAS = ("early", "late")
NPERM = 1000
FEATS = {"D1_depth_rel": ("D1", np.log(0.5)), "D2_imbalance": ("D2", 1 / 3),
         "D3_mkt_depth_rel": ("D3_mkt", np.log(0.7)), "D4_btc_depth_rel": ("D4_btc", np.log(0.7))}


def refusals() -> list[str]:
    rel = str(C.PREREG.relative_to(C.STRAT))
    if not C._git("log", "-1", "--format=%H", "--", rel):
        return ["preregistration.json is not committed"]
    if C._git("status", "--porcelain", "--", rel):
        return ["preregistration.json has uncommitted changes"]
    return []


def attach(t: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    f = feat.set_index(pd.DatetimeIndex(pd.to_datetime(feat["date"], utc=True)))
    T = pd.DatetimeIndex(pd.to_datetime(t["open_date"], utc=True)).as_unit("ns")
    f.index = f.index.as_unit("ns")
    out = pd.DataFrame(index=t.index)
    for name, (col, _) in FEATS.items():
        if col in ("D1", "D2"):
            vals = [f[f"{p.split('/')[0]}_{col}"].get(ts, np.nan) if f"{p.split('/')[0]}_{col}" in f else np.nan
                    for p, ts in zip(t["pair"], T)]
            out[name] = np.asarray(vals, float)
        elif col in f:
            out[name] = f[col].reindex(T).to_numpy(float)
    return out


def auc(x, y):
    r = pd.Series(x).rank().to_numpy()
    n1 = y.sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def hist(t, X, rng) -> dict:
    pp = (t["profit_abs"] * t["scale_pp_per_abs"]).to_numpy(float)
    loser = (t["net5"] < 0).to_numpy()
    deep = (t["profit_ratio"] < -0.05).to_numpy()
    od = pd.to_datetime(t["open_date"], utc=True)
    b25 = ((od >= C.B25[0]) & (od < C.B25[1])).to_numpy()
    out = {}
    for name, (_, cut) in FEATS.items():
        x = X[name].to_numpy(float)
        gate = np.nan_to_num(x, nan=np.inf) < cut                    # loser side is "low" for all four
        row = {}
        for e in ERAS:
            m = (t["era"] == e).to_numpy()
            ok = m & np.isfinite(x)
            a = auc(x[ok], loser[ok])
            null = np.array([auc(x[ok], rng.permutation(loser[ok])) for _ in range(NPERM)])
            idx = np.flatnonzero(m)
            g, v = gate[idx], pp[idx]
            sh = np.array([-(v * np.roll(g, rng.integers(1, len(g)))).sum() for _ in range(NPERM)])
            row[e] = {"n": int(m.sum()), "coverage": round(float(ok.sum() / m.sum()), 3), "losers": int(loser[ok].sum()),
                      "auc": round(float(a), 4), "p05": round(float(np.quantile(null, 0.05)), 4),
                      "h1_sep": bool(a < np.quantile(null, 0.05)),
                      "fires": int(g.sum()), "fire_share": round(float(g.mean()), 3),
                      "skipped_losers": int((g & loser[idx]).sum()), "skipped_winners": int((g & ~loser[idx]).sum()),
                      "deep_skip_rate": round(float(g[deep[idx]].mean()), 3) if deep[idx].any() else None,
                      "delta_pp": round(float(-(v * g).sum()), 3), "p95_shift": round(float(np.quantile(sh, 0.95)), 3)}
        row["b25_delta_usdt"] = round(float(-(t["profit_abs"].to_numpy(float) * gate)[b25].sum()), 2)
        row["hist_pass"] = bool(all(row[e]["delta_pp"] >= 0 and row[e]["fire_share"] >= 0.03 for e in ERAS)
                                and any(row[e]["delta_pp"] > max(0.0, row[e]["p95_shift"]) for e in ERAS))
        out[name] = row
    return out


def forward_status() -> dict:
    from research.burst_sizer.instrument import trades

    t = trades("fwd_width_b150w")
    t["open_date"] = pd.to_datetime(t["open_date"], utc=True)
    t = t[t["open_date"] >= pd.Timestamp(C.LIVE_START)].reset_index(drop=True)
    X = attach(t, pd.read_feather(C.RESULTS / "live_depth.feather"))
    cov = X.notna().all(axis=1) if len(X.columns) else pd.Series(False, index=t.index)
    los = int(((t["profit_abs"] < 0) & cov).sum())
    return {"trades_source": "fwd_width_b150w (048, to 2026-11-10)", "trades": len(t), "with_depth": int(cov.sum()),
            "losers_with_depth": los, "needed": 30, "status": "WAITING" if los < 30 else "READ"}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    bad = refusals()
    if bad:
        print("REFUSED:", bad)
        return 2
    if "--forward" in argv:
        fs = forward_status()
        C.write_json(C.RESULTS / "forward.json", fs)
        print(fs)
        return 0
    t = pd.read_feather(C.STRAT / "research" / "bear_anatomy" / "trades_anatomy.feather")
    t = t[t["era"].isin(ERAS)].reset_index(drop=True)
    X = attach(t, pd.read_feather(C.RESULTS / "hist_depth.feather"))
    res = hist(t, X, np.random.default_rng(C.SEED))
    C.write_json(C.RESULTS / "hist_screen.json", res)
    for k, r in res.items():
        print(f"{k:>17} pass={r['hist_pass']!s:5} b25={r['b25_delta_usdt']:>8}  " + "  ".join(
            f"{e}: cov={r[e]['coverage']} auc={r[e]['auc']} (p05 {r[e]['p05']}) fire={r[e]['fire_share']} "
            f"lo/wi={r[e]['skipped_losers']}/{r[e]['skipped_winners']} deep={r[e]['deep_skip_rate']} "
            f"d={r[e]['delta_pp']} p95={r[e]['p95_shift']}" for e in ERAS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
