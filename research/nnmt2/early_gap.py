"""041 diagnostic (descriptive only, no rule; user request 2026-11-04): why do the triple-barrier EV arms lose the
early half (f00-f07) to mt2b by 13-17 pp while roughly matching it late?

Per arm and fold, from the committed backtest records (regime/arms) and the OHLC cache:
  P&L (wallet_profit_pct), trades, mean / median per-trade net return, win rate, entry-bar barrier
  w = 4 x ATR14/close, the label outcome of each entry under MT2T's barrier (research.nnmt2.mt2tx.replay: up / down /
  timeout -> P(up | hit), hit share), the share of entries within +-1 h of an mt2b entry on the same pair, and
  per-pair P&L. Writes research/nnmt2/early_gap.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.early_gap
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNMT")]
USER = STRAT.parent
OUT = Path(__file__).resolve().parent / "early_gap.json"
ARMS = ("mt2b", "mt2tevo", "mt2tev", "mt2fevo", "mt2bx")
EARLY = [f"f{i:02d}" for i in range(8)]
LATE = [f"f{i:02d}" for i in range(8, 15)]
SPEC = {"horizon": 48, "atr_scale": 4.0}  # MT2T's barrier, for every arm (one yardstick)


def trades(arm: str, fid: str) -> tuple[dict, pd.DataFrame]:
    from freqtrade.data.btanalysis import load_backtest_data

    rec = json.loads((STRAT / "regime" / "arms" / f"{arm}_{fid}_{fid.upper()}.json").read_text())
    t = load_backtest_data(USER / "backtest_results" / rec["result_file"], rec["strategy"])
    t = t.assign(date=pd.to_datetime(t["open_date"], utc=True) - pd.Timedelta("15min"))
    return rec, t


def main() -> int:
    from research.nnmt2.mt2tx import _ohlc, replay

    cache, rows, per_pair, entries = {}, [], [], {}
    for arm in ARMS:
        for fid in EARLY + LATE:
            rec, t = trades(arm, fid)
            entries[(arm, fid)] = t[["pair", "date"]]
            w = []
            for pair, g in t.groupby("pair", sort=False):
                c = cache.setdefault(pair, _ohlc(pair))
                m = g[["date"]].merge(c[["date", "atr", "close"]], on="date", how="left")
                w.append(pd.Series((SPEC["atr_scale"] * m["atr"] / m["close"]).to_numpy(), index=g.index))
            t["w"] = pd.concat(w).reindex(t.index) if w else np.nan
            e = replay(t, SPEC, cache)["exp_reason"]
            hit = e.isin(["barrier_up", "barrier_down"])
            rows.append({"arm": arm, "fold": fid, "half": "early" if fid in EARLY else "late",
                         "pnl": rec["wallet_profit_pct"], "n": len(t),
                         "ret_mean_pct": 100 * t["profit_ratio"].mean(), "ret_median_pct": 100 * t["profit_ratio"].median(),
                         "win": (t["profit_ratio"] > 0).mean(), "w_median_pct": 100 * t["w"].median(),
                         "hit_share": hit.mean(), "p_up_hit": (e[hit] == "barrier_up").mean() if hit.any() else np.nan})
            pp = t.groupby("pair")["profit_abs"].sum()
            per_pair += [{"arm": arm, "fold": fid, "pair": p, "profit_abs": v} for p, v in pp.items()]
    df = pd.DataFrame(rows)
    for r in df.itertuples():  # overlap with mt2b's entries (same pair, |dt| <= 1 h)
        a, b = entries[(r.arm, r.fold)], entries[("mt2b", r.fold)]
        if r.arm == "mt2b" or not len(a):
            continue
        m = a.reset_index().merge(b, on="pair", suffixes=("", "_b"))
        near = m[(m["date"] - m["date_b"]).abs() <= pd.Timedelta("1h")]["index"].nunique()
        df.loc[r.Index, "overlap_mt2b"] = near / len(a)
    pp = pd.DataFrame(per_pair)
    pp["half"] = np.where(pp["fold"].isin(EARLY), "early", "late")
    pair_half = pp.groupby(["arm", "half", "pair"])["profit_abs"].sum().unstack("arm").fillna(0.0)
    for arm in ARMS[1:]:
        pair_half[f"{arm}-mt2b"] = pair_half[arm] - pair_half["mt2b"]
    agg = {"pnl": "sum", "n": "sum", "ret_mean_pct": "mean", "win": "mean", "w_median_pct": "median",
           "hit_share": "mean", "p_up_hit": "mean", "overlap_mt2b": "mean"}
    halves = df.groupby(["arm", "half"]).agg(agg).round(3)
    folds = df.pivot(index="fold", columns="arm", values="pnl").round(2)
    out = {"note": "descriptive only; mean of per-fold values for rates, sums for pnl / n",
           "halves": halves.reset_index().to_dict("records"),
           "fold_pnl": folds.reset_index().to_dict("records"),
           "per_fold": df.round(4).to_dict("records"),
           "pair_half_profit_abs": pair_half.round(2).reset_index().to_dict("records")}
    OUT.write_text(json.dumps(out, indent=1, default=float))
    pd.set_option("display.width", 200)
    print(halves.to_string(), "\n\nP&L per fold\n", folds.to_string(), "\n\nper pair, profit_abs\n",
          pair_half.round(1).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
