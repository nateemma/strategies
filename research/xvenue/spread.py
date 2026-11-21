"""066: binance.us quoted cost and round trips on large-gap bars, from the 036 live1 depth recordings
(preregistration_spread.json). Forward data (2026-10-16 on), CPU-only.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.xvenue.spread

Writes results/spread.json.
"""
from __future__ import annotations

import gzip
import json
import sys

import numpy as np
import pandas as pd

from research.live_pnl.depth import walk_cost_bps
from research.xvenue.screen import DATA, OUT, PAIRS, _boot_mean

REC = DATA / "live_nnnc" / "live1"
CB = DATA / "external" / "coinbase"
HS = (4, 8, 16)
STAKE = 150.0
Q = pd.Timedelta(minutes=15)


def _cb(pid: str) -> pd.Series:
    t = pd.concat([pd.read_feather(CB / f"{pid}.feather"), pd.read_feather(CB / f"{pid}_ext.feather")])
    t = t.drop_duplicates("time").set_index(pd.DatetimeIndex(t.drop_duplicates("time").time))
    return t.close.where(t.volume > 0)


def snapshots() -> pd.DataFrame:
    rows = []
    for f in sorted(REC.glob("depth-*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("trigger") != "schedule" or r.get("depth_missing") or not r.get("bids") or not r.get("asks"):
                    continue
                mid = float(r["mid"])
                bid, ask = float(r["bids"][0][0]), float(r["asks"][0][0])
                buy, _ = walk_cost_bps(r["asks"], mid, STAKE, "buy")
                sell, _ = walk_cost_bps(r["bids"], mid, STAKE, "sell")
                rows.append({"pair": r["pair"].split("/")[0], "T": pd.Timestamp(r["time"]), "mid": mid,
                             "half_spread_bp": (ask - bid) / 2 / mid * 1e4, "buy_bp": buy, "sell_bp": sell})
    s = pd.DataFrame(rows).drop_duplicates(["pair", "T"])
    s["T"] = pd.to_datetime(s["T"], utc=True)
    return s


def main() -> int:
    rng = np.random.default_rng(1)
    g = json.loads((OUT / "screen_coinbase.json").read_text())   # noqa: F841 (064 output must exist)
    usdt = _cb("USDT-USD")
    usdt = usdt.reindex(pd.date_range(usdt.index.min(), usdt.index.max(), freq="15min")).ffill(limit=4)
    # fixed cut: 90th percentile of 064's gap over f14's test window
    from research.wfilter.scores import plan_folds
    from research.xvenue.screen_coinbase import _cb as cb064
    from research.xvenue.screen_coinbase import pair_frame

    f14 = next(f for f in plan_folds("w_free_b150w") if f["fold_id"] == "f14")
    u064 = cb064("USDT-USD").close
    u064 = u064.reindex(pd.date_range(u064.index.min(), f14["test_end"], freq="15min")).ffill(limit=4)
    hist = pd.concat([pair_frame(s, u064).gap for s in PAIRS])
    hist = hist[(hist.index >= f14["test_start"]) & (hist.index < f14["test_end"])]
    cut = float(np.nanquantile(hist, 0.9))

    S = snapshots()
    parts = []
    for s in PAIRS:
        x = S[S.pair == s].set_index("T").sort_index()
        f = pd.read_feather(DATA / "binanceus" / f"{s}_USDT-15m.feather")
        uc = f.set_index(pd.DatetimeIndex(pd.to_datetime(f["date"], utc=True))).close
        cb = _cb(f"{s}-USD") / usdt.reindex(_cb(f"{s}-USD").index)
        bar = x.index - Q                                         # the bar that closed at T
        x["gap_last"] = np.log(cb.reindex(bar).to_numpy()) - np.log(uc.reindex(bar).to_numpy())
        x["gap_mid"] = np.log(cb.reindex(bar).to_numpy()) - np.log(x.mid.to_numpy())
        for h in HS:
            y = x.reindex(x.index + h * Q)
            x[f"mid_{h}"] = (np.log(y.mid.to_numpy()) - np.log(x.mid.to_numpy())) * 1e4
            # buy VWAP at T, sell VWAP at T+h
            x[f"rt_{h}"] = (np.log(y.mid.to_numpy() * (1 - y.sell_bp.to_numpy() / 1e4))
                            - np.log(x.mid.to_numpy() * (1 + x.buy_bp.to_numpy() / 1e4))) * 1e4
        parts.append(x.reset_index())
    X = pd.concat(parts)
    X["day"] = X["T"].dt.floor("D")
    X = X[X.gap_last.notna()]
    X["top"] = X.gap_last >= cut

    def block(e: pd.DataFrame) -> dict:
        r = {"n": int(len(e)), "half_spread_bp_median": round(float(e.half_spread_bp.median()), 2),
             "entry_walk_bp_mean": round(float(e.buy_bp.mean()), 2),
             "round_trip_cost_bp_mean": round(float((e.buy_bp + e.sell_bp).mean()), 2),
             "gap_last_bp_mean": round(float(e.gap_last.mean() * 1e4), 2),
             "gap_mid_bp_mean": round(float(e.gap_mid.mean() * 1e4), 2)}
        for h in HS:
            for k in ("mid", "rt"):
                v = e[f"{k}_{h}"]
                ok = v.notna().to_numpy()
                mu, ci, _ = _boot_mean(v.to_numpy()[ok] / 1e4, e.day.to_numpy()[ok], rng)
                r[f"{k}_h{h}_bp"] = {"mean": round(mu * 1e4, 2), "ci": [round(c * 1e4, 2) for c in ci], "n": int(ok.sum())}
        return r

    out = {"cut_bp": round(cut * 1e4, 2), "span": [str(X["T"].min()), str(X["T"].max())],
           "days": int(X.day.nunique()), "all": block(X), "top": block(X[X.top]),
           "top_share": round(float(X.top.mean()), 4),
           "Q1_quote_share_of_gap_top": round(float(X[X.top].gap_mid.mean() / X[X.top].gap_last.mean()), 3),
           "per_pair_top": {s: block(X[X.top & (X.pair == s)]) for s in PAIRS if (X.top & (X.pair == s)).sum() >= 20},
           "per_pair_cost_all": {s: {"half_spread_bp_median": round(float(X[X.pair == s].half_spread_bp.median()), 2),
                                     "round_trip_cost_bp_mean": round(float((X[X.pair == s].buy_bp + X[X.pair == s].sell_bp).mean()), 2),
                                     "top_n": int((X.top & (X.pair == s)).sum())} for s in PAIRS}}
    out["forward_consistent_h8"] = bool(out["top"]["rt_h8_bp"]["ci"][0] > 0)
    (OUT / "spread.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("cut_bp", "span", "days", "top_share", "Q1_quote_share_of_gap_top",
                                           "forward_consistent_h8")}))
    for k in ("all", "top"):
        print(k, json.dumps(out[k]))
    print(json.dumps(out["per_pair_cost_all"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
