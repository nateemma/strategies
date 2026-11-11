"""053 amendment 1: reversed-sign D3 market-depth stake sizer (preregistration_amend1.json).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_gate.sizer [--forward]

Refuses unless both pre-registration files are committed and unchanged.
-> results/sizer_hist.json, results/sizer_forward.json.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.depth_gate import common as C
from research.depth_gate import screen as S

AMEND = C.HERE / "preregistration_amend1.json"
Q, MINP, NPERM = 0.010, 672, 1000
ERAS = ("early", "late")


def refusals() -> list[str]:
    bad = S.refusals()
    rel = str(AMEND.relative_to(C.STRAT))
    if not C._git("log", "-1", "--format=%H", "--", rel):
        bad.append("preregistration_amend1.json is not committed")
    elif C._git("status", "--porcelain", "--", rel):
        bad.append("preregistration_amend1.json has uncommitted changes")
    return bad


def rank_cut(feat: pd.DataFrame) -> pd.Series:
    """Expanding q-quantile of D3 over bars strictly before T (>= MINP non-missing), indexed by bar date."""
    x = feat.set_index(pd.DatetimeIndex(pd.to_datetime(feat["date"], utc=True)).as_unit("ns"))["D3_mkt"]
    return x.shift(1).expanding(min_periods=MINP).quantile(Q)


def masks(t: pd.DataFrame, feat: pd.DataFrame) -> tuple[np.ndarray, dict]:
    x = S.attach(t, feat)["D3_mkt_depth_rel"].to_numpy(float)
    T = pd.DatetimeIndex(pd.to_datetime(t["open_date"], utc=True)).as_unit("ns")
    qb = rank_cut(feat).reindex(T).to_numpy(float)
    return x, {"a_fixed": np.nan_to_num(x, nan=np.inf) < np.log(0.7),
               "b_rank_matched": np.isfinite(qb) & (np.nan_to_num(x, nan=np.inf) < qb)}


def stats(v, g, rng, months=None) -> dict:
    share = float(g.mean()) if len(g) else 0.0
    d = float(v[g].sum())
    sh = np.array([v[np.roll(g, rng.integers(1, len(g)))].sum() for _ in range(NPERM)]) if len(g) > 1 else np.zeros(1)
    out = {"n": int(len(g)), "fires": int(g.sum()), "share": round(share, 3), "delta_pp": round(d, 3),
           "excess_pp": round(d - share * float(v.sum()), 3), "p95_shift": round(float(np.quantile(sh, 0.95)), 3)}
    if months is not None and g.any():
        m = months[g].value_counts(normalize=True)
        out["top_month"] = [m.index[0], round(float(m.iloc[0]), 3)]
        out["single_episode"] = bool(m.iloc[0] > 0.60)
    return out


def hist() -> dict:
    from research.burst_sizer.shares import flags

    t = pd.read_feather(C.STRAT / "research" / "bear_anatomy" / "trades_anatomy.feather")
    t = t[t["era"].isin(ERAS)].sort_values("open_date").reset_index(drop=True)
    feat = pd.read_feather(C.RESULTS / "hist_depth.feather")
    _, mk = masks(t, feat)
    burst = flags(t)
    pp = (t["profit_abs"] * t["scale_pp_per_abs"]).to_numpy(float)
    od = pd.to_datetime(t["open_date"], utc=True)
    months = od.dt.strftime("%Y-%m").reset_index(drop=True)
    b25 = ((od >= C.B25[0]) & (od < C.B25[1])).to_numpy()
    rng = np.random.default_rng(C.SEED)
    res = {}
    for name, g in mk.items():
        row = {}
        for e in ERAS:
            idx = np.flatnonzero((t["era"] == e).to_numpy())
            r = stats(pp[idx], g[idx], rng, months.iloc[idx].reset_index(drop=True))
            gb, bb = g[idx], burst[idx]
            r["both_with_burst"] = int((gb & bb).sum())
            r["phi_vs_burst"] = round(float(np.corrcoef(gb, bb)[0, 1]), 3) if gb.std() and bb.std() else None
            nb = ~bb
            r["excess_pp_non_burst"] = stats(pp[idx][nb], gb[nb], rng)["excess_pp"]
            row[e] = r
        row["b25_delta_usdt"] = round(float((t["profit_abs"].to_numpy(float) * g)[b25].sum()), 2)
        row["hist_sizer_pass"] = bool(
            all(row[e]["excess_pp"] > 0 and row[e]["share"] >= 0.03 and not row[e].get("single_episode", False)
                for e in ERAS)
            and any(row[e]["delta_pp"] > row[e]["p95_shift"] for e in ERAS))
        res[name] = row
    res["primary"] = "a_fixed"
    return res


def forward() -> dict:
    from research.burst_sizer.instrument import trades

    t = trades("fwd_width_b150w")
    t["open_date"] = pd.to_datetime(t["open_date"], utc=True)
    t = t[t["open_date"] >= pd.Timestamp(C.LIVE_START)].sort_values("open_date").reset_index(drop=True)
    x, mk = masks(t, pd.read_feather(C.RESULTS / "live_depth.feather"))
    cov = np.isfinite(x)
    los = int(((t["profit_abs"] < 0).to_numpy() & cov).sum())
    out = {"trades_source": "fwd_width_b150w (048, to 2026-11-10)", "trades": len(t), "with_depth": int(cov.sum()),
           "losers_with_depth": los, "needed": 30,
           "fires": {k: int(v.sum()) for k, v in mk.items()}, "primary": "b_rank_matched"}
    if los < 30:
        out["status"] = "WAITING"                    # outcomes of fired trades are not read before the reading
        return out
    out["status"] = "READ_DUE: implement the reading per preregistration_amend1.json forward_rule"
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    bad = refusals()
    if bad:
        print("REFUSED:", bad)
        return 2
    if "--forward" in argv:
        r = forward()
        C.write_json(C.RESULTS / "sizer_forward.json", r)
        print(r)
        return 0
    r = hist()
    C.write_json(C.RESULTS / "sizer_hist.json", r)
    for k, v in r.items():
        if k == "primary":
            continue
        print(f"{k:>15} pass={v['hist_sizer_pass']!s:5} b25={v['b25_delta_usdt']:>8}  " + "  ".join(
            f"{e}: fires={v[e]['fires']} ({v[e]['share']}) d={v[e]['delta_pp']} p95={v[e]['p95_shift']} "
            f"exc={v[e]['excess_pp']} top={v[e].get('top_month')} burst_both={v[e]['both_with_burst']} "
            f"phi={v[e]['phi_vs_burst']} exc_nb={v[e]['excess_pp_non_burst']}" for e in ERAS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
