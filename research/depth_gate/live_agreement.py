"""053 live-source check: does the binance.us recorded book track the UM archive's D3? Descriptive, nothing adopted.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_gate.live_agreement

Archive D3 = features.build on um_bars (±1% notional, the backtest feature); live D3 = live_depth.feather
(binance.us top-20 book, same recipe). Overlap = bars where both are defined. Reports level / change correlation,
per-pair D1 correlation, best lead/lag, and thin-flag agreement at matched rates (each series' own quantile
over the overlap) vs a day-block shuffle null. -> results/live_agreement.json

Option 1 (11-14): the live D3 is also rebuilt from the recorded levels within ±1% of mid ("band1", the archive's
definition) instead of the whole top-20 book ("top20"). "reach" = share of snapshots whose top 20 levels span the
full ±1% on that side; where they don't, band1 = all recorded levels (truncated). "band1_reach" repeats the
comparison on the pairs whose top 20 reaches ±1% on both sides in >= 95% of snapshots (a data-coverage rule), with
the archive D3 rebuilt from the same pairs. Snapshots with no notional within ±1% on a side (mid off the book,
26 of 28,020) are dropped.
"""
from __future__ import annotations

import gzip
import json
import sys

import numpy as np
import pandas as pd

from research.depth_gate import common as C
from research.depth_gate import features as F

RATES = (0.01, 0.05, 0.10)
NULL_DRAWS = 2000


def archive_d3(only=None) -> pd.DataFrame:
    u = pd.read_feather(C.RESULTS / "um_bars.feather").set_index("date")
    out = pd.DataFrame(index=u.index)
    for c in [c[:-4] for c in u.columns if c.endswith("_bid") and (only is None or c[:-8] in only)]:
        f = F.pair_features(u[[f"{c}_bid", f"{c}_ask"]].set_axis(["bid", "ask"], axis=1))
        out[f"{c[:-4]}_D1"] = f["D1"]
    d1 = out.copy()
    out["D3_mkt"] = d1.median(axis=1).where(d1.notna().sum(axis=1) >= (6 if only is None else len(only)))
    return out


def snapshots_live_band() -> tuple[dict, dict]:
    rows, reach = {}, {}
    for f in sorted(C.LIVE.glob("depth-*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                d = json.loads(line)
                if d.get("trigger") != "schedule" or d.get("depth_missing") or not d.get("bids") or not d.get("asks"):
                    continue
                b, a = d["bids"], d["asks"]
                mid = float(d.get("mid") or (b[0][0] + a[0][0]) / 2)
                lo, hi = mid * 0.99, mid * 1.01
                bid = sum(p * q for p, q in b if p >= lo)
                ask = sum(p * q for p, q in a if p <= hi)
                full = b[-1][0] <= lo and a[-1][0] >= hi
                if bid <= 0 or ask <= 0:
                    continue
                sym = d["pair"].replace("/", "")
                rows.setdefault(sym, []).append((d["time"], bid, ask))
                reach.setdefault(sym, []).append((b[-1][0] <= lo, a[-1][0] >= hi, full))
    out = {}
    for sym, r in rows.items():
        df = pd.DataFrame(r, columns=["timestamp", "bid", "ask"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        out[sym] = df.sort_values("timestamp").drop_duplicates("timestamp")
    rch = {s[:-4]: dict(zip(("bid", "ask", "both"), np.mean(v, axis=0).round(3).tolist())) for s, v in reach.items()}
    return out, rch


def flag_agreement(a: pd.Series, b: pd.Series, rate: float, rng) -> dict:
    fa, fb = a <= a.quantile(rate), b <= b.quantile(rate)
    both = int((fa & fb).sum())
    jac = both / int((fa | fb).sum())
    # null: shuffle whole days of the live flag (keeps intraday clustering)
    days = fb.index.floor("D")
    blocks = [fb[days == d].to_numpy() for d in days.unique()]
    null = []
    for _ in range(NULL_DRAWS):
        perm = rng.permutation(len(blocks))
        s = np.concatenate([blocks[i] for i in perm])[: len(fa)]
        n = min(len(s), len(fa))
        null.append((fa.to_numpy()[:n] & s[:n]).sum())
    null = np.array(null)
    return {"rate": rate, "n_flags": int(fa.sum()), "both": both, "jaccard": round(jac, 3),
            "p_archive_thin_given_live_thin": round(both / int(fb.sum()), 3),
            "null_both_mean": round(float(null.mean()), 2), "p_vs_null": round(float((null >= both).mean()), 4)}


def metrics(a: pd.DataFrame, lv: pd.DataFrame, rng) -> dict:
    j = pd.concat({"arc": a["D3_mkt"], "live": lv["D3_mkt"]}, axis=1).dropna()
    pairs = {}
    for c in [c for c in lv.columns if c.endswith("_D1")]:
        x = pd.concat([a[c], lv[c]], axis=1).dropna()
        pairs[c[:-3]] = round(float(x.iloc[:, 0].corr(x.iloc[:, 1])), 3)
    lags = {k: round(float(j["arc"].corr(j["live"].shift(k))), 3) for k in range(-8, 9)}
    return {
        "overlap": [str(j.index.min()), str(j.index.max()), len(j)],
        "level_corr": round(float(j["arc"].corr(j["live"])), 3),
        "rank_corr": round(float(j["arc"].corr(j["live"], method="spearman")), 3),
        "change_corr": round(float(j["arc"].diff().corr(j["live"].diff())), 3),
        "daily_mean_corr": round(float(j.resample("D").mean().corr().iloc[0, 1]), 3),
        "lead_lag_corr (live shifted by k bars)": lags,
        "per_pair_D1_corr": pairs,
        "sd": {"arc": round(float(j["arc"].std()), 3), "live": round(float(j["live"].std()), 3)},
        "archive_cut_a_fires": int((j["arc"] < np.log(0.7)).sum()),
        "live_cut_a_fires": int((j["live"] < np.log(0.7)).sum()),
        "flags": [flag_agreement(j["arc"], j["live"], r, rng) for r in RATES],
        "episodes": episodes(j),
    }


def episodes(j: pd.DataFrame) -> dict:
    out = {}
    for r in RATES[:2]:
        fa, fb = j["arc"] <= j["arc"].quantile(r), j["live"] <= j["live"].quantile(r)
        both = j.index[fa & fb].to_series()
        eb = (both.diff() > pd.Timedelta("2h")).cumsum()
        ea = j.index[fa].to_series()
        g = (ea.diff() > pd.Timedelta("2h")).cumsum()
        hit = [bool(fb[(j.index >= s.min() - pd.Timedelta("1h")) & (j.index <= s.max() + pd.Timedelta("1h"))].any())
               for _, s in ea.groupby(g.values)]
        out[str(r)] = {"both_bars": len(both), "both_episodes": int(eb.nunique()),
                       "largest_episode_bars": int(both.groupby(eb.values).size().max()) if len(both) else 0,
                       "archive_episodes": len(hit), "caught_by_live_within_1h": sum(hit)}
    return out


def main() -> int:
    a = archive_d3()
    lv = pd.read_feather(C.RESULTS / "live_depth.feather").set_index("date")
    lv.index = lv.index.as_unit("ns")
    snaps, reach = snapshots_live_band()
    grid = pd.date_range(C.LIVE_START, lv.index.max(), freq="15min")
    b1 = F.build(snaps, grid, btc=False).set_index("date")
    full = sorted(k for k, v in reach.items() if v["both"] >= 0.95)
    br = F.build({k: v for k, v in snaps.items() if k[:-4] in full}, grid, btc=False).set_index("date")
    d1 = br[[f"{k}_D1" for k in full]]
    br["D3_mkt"] = d1.median(axis=1).where(d1.notna().all(axis=1))
    out = {"top20": metrics(a, lv, np.random.default_rng(C.SEED)),
           "band1": metrics(a, b1, np.random.default_rng(C.SEED)),
           "band1_reach": dict(pairs=full, **metrics(archive_d3(full), br, np.random.default_rng(C.SEED))),
           "band1_reach_share": reach}
    (C.RESULTS / "live_agreement.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
