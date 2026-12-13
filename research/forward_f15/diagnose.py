"""f15 Kraken loss diagnostic (descriptive, post-hoc; user 2026-12-13 "yes, start with the f15 loss diagnostic").

Reads only trades already produced by the f15 blind fold (9d4cb7c6) and the committed f00-f14 g03 / g02 runs.
No new backtests, no change to any verdict. Writes research/forward_f15/diagnosis/{diagnosis.json,diagnosis.md}.

Questions:
  1. entries vs sizing: what would the same entries have made at one equal stake?
  2. agree vs disagree: did the trades the model sized up do worse, and was that new on f15?
  3. where: by month, week, pair, exit reason; how concentrated are the losses?
  4. market: equal-weight buy-and-hold of the Kraken pairs over the same months.
  5. fees: gross vs Kraken taker cost.

  PYTHONPATH=.:evaluation python -m research.forward_f15.diagnose
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.forward_f15 import f15
from research.venue_kraken.tiers import with_tiers

HERE = Path(__file__).resolve().parent
OUT = HERE / "diagnosis"
STRAT = HERE.parents[1]
FOLDS = STRAT / "evaluation" / "folds"
KDATA = STRAT.parent / "data" / "kraken_f15"
WALLET = 10_000.0
DAYS = 90
T0, T1 = pd.Timestamp("2026-09-07", tz="UTC"), pd.Timestamp("2026-12-06 23:45", tz="UTC")


def _hist(run_id: str) -> pd.DataFrame:
    """committed f00-f14 trades of a Kraken book (seed 1)"""
    from evaluation.pool import pool

    r = pool(json.loads((FOLDS / f"plan_{run_id}.json").read_text()))
    t = pd.DataFrame(r["trades"])
    t["agree"] = t.enter_tag.astype(str).str.endswith(":agree")
    t["era"] = np.where(t.fold_id.str[1:].astype(int) <= 7, "early", "late")
    return t


def _ad(t: pd.DataFrame) -> dict:
    """agree vs disagree: per-trade return (unsized) and net taker USD (sized)"""
    out = {}
    for k, g in (("agree", t[t.agree]), ("disagree", t[~t.agree])):
        out[k] = {"n": int(len(g)), "mean_ret_pct": round(100 * g.profit_ratio.mean(), 3),
                  "win_rate": round(float((g.profit_ratio > 0).mean()), 3),
                  "mean_stake": round(float(g.stake_amount.mean()), 1)}
        if "net_taker" in g:
            out[k]["net_taker_usd"] = round(float(g.net_taker.sum()), 1)
    out["agree_minus_disagree_ret_pct"] = round(out["agree"]["mean_ret_pct"] - out["disagree"]["mean_ret_pct"], 3)
    return out


def _equal_stake(t: pd.DataFrame) -> float:
    """net taker of the same trades if every one had the book's mean stake"""
    s = t.stake_amount.mean()
    return float((t.net_taker / t.stake_amount * s).sum())


def _pct(usd: float) -> float:
    return round(100 * usd / WALLET / (DAYS / 365.25), 2)


def _group(t: pd.DataFrame, key) -> list:
    rows = []
    for k, g in t.groupby(key):
        a, d = g[g.agree], g[~g.agree]
        rows.append({"key": str(k), "n": int(len(g)), "n_agree": int(len(a)),
                     "net_taker_usd": round(float(g.net_taker.sum()), 1),
                     "equal_stake_usd": round(float((g.net_taker / g.stake_amount * t.stake_amount.mean()).sum()), 1),
                     "agree_ret_pct": round(100 * a.profit_ratio.mean(), 2) if len(a) else None,
                     "disagree_ret_pct": round(100 * d.profit_ratio.mean(), 2) if len(d) else None})
    return rows


def _market() -> dict:
    """equal-weight buy-and-hold of the kraken_f15 pairs, per month of the f15 window"""
    closes = {}
    for f in sorted(KDATA.glob("*-15m.feather")):
        d = pd.read_feather(f, columns=["date", "close"]).set_index("date").close
        closes[f.name.split("-")[0]] = d[(d.index >= T0) & (d.index <= T1)]
    px = pd.DataFrame(closes).ffill()
    out = {"pairs": len(px.columns), "window_ret_pct": round(100 * float((px.iloc[-1] / px.iloc[0] - 1).mean()), 2),
           "by_pair_ret_pct": {k: round(100 * float(v), 1) for k, v in (px.iloc[-1] / px.iloc[0] - 1).items()}}
    m = px.groupby(px.index.to_period("M"))
    out["by_month_ret_pct"] = {str(k): round(100 * float((g.iloc[-1] / g.iloc[0] - 1).mean()), 2) for k, g in m}
    return out


def main() -> int:
    OUT.mkdir(exist_ok=True)
    books = {b: with_tiers(f15.trades(b)) for b in ("g03_s1", "g03_s2", "g02_s1", "g02_s2")}
    pls = {f"pl{k:02d}_s1": with_tiers(f15.trades(f"pl{k:02d}_s1")) for k in range(1, 11)}
    g = books["g03_s1"]
    for t in books.values():
        t["week"] = pd.to_datetime(t.open_date, utc=True).dt.tz_localize(None).dt.to_period("W").astype(str)

    res = {"label": "DESCRIPTIVE, post-hoc; no verdict changes. f15 = 2026-09-07 .. 12-06, Kraken taker at a $10k wallet.",
           "books": {}}
    for b, t in books.items():
        gross, net = float(t.profit_abs.sum()), float(t.net_taker.sum())
        eq = _equal_stake(t)
        res["books"][b] = {"trades": int(len(t)), "gross_usd": round(gross, 1), "fees_and_spread_usd": round(gross - net, 1),
                           "net_taker_usd": round(net, 1), "net_taker_pct_yr": _pct(net),
                           "equal_stake_net_usd": round(eq, 1), "equal_stake_pct_yr": _pct(eq),
                           "sizing_effect_usd": round(net - eq, 1), "agree_disagree": _ad(t)}
    res["placebo_s1_sizing_effect_usd"] = sorted(round(float(t.net_taker.sum()) - _equal_stake(t), 1) for t in pls.values())

    # was the agree / disagree inversion new on f15?
    hist = {}
    for name, rid in (("g03", "kn_cs_aro_g03"), ("g02", "kn_cs_aro")):
        h = _hist(rid)
        hist[name] = {e: _ad(x) for e, x in h.groupby("era")}
        hist[name]["per_fold_agree_minus_disagree_ret_pct"] = {
            f: round(100 * (x[x.agree].profit_ratio.mean() - x[~x.agree].profit_ratio.mean()), 2) for f, x in h.groupby("fold_id")}
    res["history_seed1"] = hist

    res["g03_s1_by_month"] = _group(g, g.month.astype(str))
    res["g03_s1_by_week"] = _group(g, "week")
    res["g03_s1_by_pair"] = sorted(_group(g, "pair"), key=lambda r: r["net_taker_usd"])
    res["g03_s1_by_exit"] = _group(g, "exit_reason")
    loss = g[g.net_taker < 0].sort_values("net_taker")
    res["g03_s1_concentration"] = {
        "losing_trades": int(len(loss)), "loss_usd": round(float(loss.net_taker.sum()), 1),
        "worst5_usd": round(float(loss.net_taker.head(5).sum()), 1),
        "worst5": loss.head(5)[["pair", "open_date", "exit_reason", "agree", "stake_amount", "profit_ratio", "net_taker"]]
                     .astype(str).to_dict("records")}
    # the same g03 trade set at equal stake is what every placebo / g02 shares; same-entry check
    res["same_entries_g03_g02"] = bool(set(zip(g.pair, g.open_date.astype(str))) ==
                                       set(zip(books["g02_s1"].pair, books["g02_s1"].open_date.astype(str))))
    res["market"] = _market()

    (OUT / "diagnosis.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: res[k] for k in ("books", "placebo_s1_sizing_effect_usd", "same_entries_g03_g02")}, indent=1))
    print(json.dumps({"history": {n: {e: v[e]["agree_minus_disagree_ret_pct"] for e in ("early", "late")} for n, v in hist.items()},
                      "g03_per_fold": hist["g03"]["per_fold_agree_minus_disagree_ret_pct"]}, indent=1))
    for k in ("g03_s1_by_month", "g03_s1_by_week", "g03_s1_by_pair", "g03_s1_by_exit"):
        print(f"\n{k}\n" + pd.DataFrame(res[k]).to_string(index=False))
    print("\nconcentration", json.dumps(res["g03_s1_concentration"], indent=1, default=str))
    print("\nmarket", json.dumps(res["market"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
