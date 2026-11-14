"""053 live-source check: does the binance.us recorded book track the UM archive's D3? Descriptive, nothing adopted.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_gate.live_agreement

Archive D3 = features.build on um_bars (±1% notional, the backtest feature); live D3 = live_depth.feather
(binance.us top-20 book, same recipe). Overlap = bars where both are defined. Reports level / change correlation,
per-pair D1 correlation, best lead/lag, and thin-flag agreement at matched rates (each series' own quantile
over the overlap) vs a day-block shuffle null. -> results/live_agreement.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.depth_gate import common as C
from research.depth_gate import features as F

RATES = (0.01, 0.05, 0.10)
NULL_DRAWS = 2000


def archive_d3() -> pd.DataFrame:
    u = pd.read_feather(C.RESULTS / "um_bars.feather").set_index("date")
    out = pd.DataFrame(index=u.index)
    for c in [c[:-4] for c in u.columns if c.endswith("_bid")]:
        f = F.pair_features(u[[f"{c}_bid", f"{c}_ask"]].set_axis(["bid", "ask"], axis=1))
        out[f"{c[:-4]}_D1"] = f["D1"]
    d1 = out.copy()
    out["D3_mkt"] = d1.median(axis=1).where(d1.notna().sum(axis=1) >= 6)
    return out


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


def main() -> int:
    a = archive_d3()
    lv = pd.read_feather(C.RESULTS / "live_depth.feather").set_index("date")
    lv.index = lv.index.as_unit("ns")
    j = pd.concat({"arc": a["D3_mkt"], "live": lv["D3_mkt"]}, axis=1).dropna()
    rng = np.random.default_rng(C.SEED)
    pairs = {}
    for c in [c for c in lv.columns if c.endswith("_D1")]:
        x = pd.concat([a[c], lv[c]], axis=1).dropna()
        pairs[c[:-3]] = round(float(x.iloc[:, 0].corr(x.iloc[:, 1])), 3)
    lags = {k: round(float(j["arc"].corr(j["live"].shift(k))), 3) for k in range(-8, 9)}
    out = {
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
    }
    (C.RESULTS / "live_agreement.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
