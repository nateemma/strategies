"""2022 bear-market check (user request 2026-11-04, "option 2"; DESCRIPTIVE, not walk-forward): mt2b and ARO
standalone (and mt2tevo, plan_y22tevo.json / research/bear2022/tevo.py), each trained ONCE on 2023-01-02..2026-09-07 (after the test era, so it has seen the future), tested on
the four 2022 quarters (plans evaluation/folds/plan_y22b.json, plan_y22aro.json). Answers only "does a rule learned
in 2023-26 survive a bear market?" -- never a verdict.

Also each arm's label ORACLE (entries on its own gbb_path label, lookahead ceiling), in 2022 and on the 15
walk-forward folds. Per arm: P&L per quarter (wallet_profit_pct on a fresh 10k wallet), the year's sum (= %/yr), trades, max drawdown;
next to the same arm's walk-forward 2023-26 rate (summed pp / 3.68 yr) and an equal-weight buy-and-hold of the
pairs over each quarter (OHLC cache). Writes research/bear2022/summary.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear2022.summary
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
#: name -> (2022 tag, walk-forward 2023-26 tag); the oracles enter on the arm's own gbb_path label (lookahead
#: ceiling, utils/LabelOracle.py) with everything else as the arm
ARMS = {"y22b": ("mt2b", "mt2b"), "y22aro": ("ARO standalone", "wf_aro_b030"),
        "y22tevo": ("mt2tevo", "mt2tevo"),
        "y22b_ora": ("mt2b label ORACLE", "mt2b_ora"), "y22aro_ora": ("ARO label ORACLE", "aro_ora")}
WF_YEARS = 1345 / 365.25


def _rec(tag: str, fid: str) -> dict:
    return json.loads((STRAT / "regime" / "arms" / f"{tag}_{fid}_{fid.upper()}.json").read_text())


def main() -> int:
    from research.indicator_screen import harvest as H

    plan = json.loads((STRAT / "evaluation" / "folds" / "plan_y22b.json").read_text())
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    closes = {p: H.read_cache(p, ["close"]).assign(date=lambda d: pd.to_datetime(d["date"], utc=True)).set_index("date")["close"]
              for p in pairs}
    out = {"note": __doc__.split("\n\n")[0], "quarters": {}, "arms": {}}
    for f in plan["folds"]:
        a, b = pd.Timestamp(f["test_start"], tz="UTC"), pd.Timestamp(f["test_end"], tz="UTC")
        r = [c[(c.index >= a) & (c.index < b)] for c in closes.values()]
        r = [s.iloc[-1] / s.iloc[0] - 1 for s in r if len(s) > 1 and s.iloc[0] > 0]
        out["quarters"][f["fold_id"]] = {"window": f["test_timerange"], "buy_hold_ew_pct": round(100 * sum(r) / len(r), 2),
                                         "pairs_with_data": len(r)}
    for tag, (name, wf) in ARMS.items():
        rows = {f["fold_id"]: _rec(tag, f["fold_id"]) for f in plan["folds"]}
        wf_pp = sum(_rec(wf, f"f{i:02d}")["wallet_profit_pct"] for i in range(15))
        out["arms"][name] = {
            "quarters": {k: {"pnl_pct": r["wallet_profit_pct"], "trades": r["n_trades"], "max_dd_pct": r["max_drawdown_pct"],
                             "win_rate": r["win_rate"]} for k, r in rows.items()},
            "year_2022_pct": round(sum(r["wallet_profit_pct"] for r in rows.values()), 2),
            "walk_forward_2023_26_pct_per_year": round(wf_pp / WF_YEARS, 2)}
    (STRAT / "research" / "bear2022" / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
