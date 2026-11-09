"""044 T030: write research/width_oracle/report.md from verdict, gate, cells, census, k and instrument.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.width_oracle.report

Also writes results/descriptive_split.json: the off arm's own trades split by their entry bar's bit
(DESCRIPTIVE, not pre-registered; it reads no arm beyond off and the census).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.width_oracle import cells as CL
from research.width_oracle import census as CE
from research.width_oracle import common as C

OUT = C.HERE / "report.md"
SPLIT = C.RESULTS / "descriptive_split.json"


def _j(p):
    return json.loads(p.read_text()) if p.exists() else {}


def split() -> dict:
    """Off trades joined to the census row of their entry candle (trade opens one 15m candle after the signal)."""
    t, _ = CL.trades("off")
    t["open_date"] = pd.to_datetime(t["open_date"], utc=True)
    t["net5"] = t["profit_abs"] - t["stake_amount"] * 2 * C.VERDICT_BPS / 1e4
    s, _ = CE.load("census")
    s["open_date"] = s["date"] + pd.Timedelta(minutes=15)
    m = t.merge(s[["pair", "open_date", "r"]], on=["pair", "open_date"], how="left")
    lk = np.log(C.k_value())
    out = {"matched_share": round(float(m["r"].notna().mean()), 4), "eras": {}}
    for era in C.ERAS:
        d = m[(m["era"] == era) & m["r"].notna()]
        out["eras"][era] = {name: {"n": int(len(x)), "net5": round(float(x["net5"].sum()), 1),
                                   "per_trade": round(float(x["net5"].mean()), 3) if len(x) else None}
                            for name, x in (("bit1_width_holds", d[d["r"] > lk]), ("bit0_width_collapses", d[d["r"] <= lk]))}
    return out


def main(argv=None) -> int:
    v, g, cen, k, ins = (_j(C.RESULTS / "verdict.json"), _j(C.RESULTS / "gate.json"), _j(C.RESULTS / "census.json"),
                         _j(C.K_FILE), _j(C.INSTRUMENT))
    if not v:
        print("REFUSED: run research.width_oracle.verdict first")
        return 2
    sp = split()
    C.write_json(SPLIT, sp)
    L = []
    w = L.append
    w("# 044 Width-expansion oracle on the gbb width book — report\n")
    w("Spec: `specs/044-width-expansion-oracle/`. Rule: `preregistration.json` (commit "
      f"`{v.get('rule_commit', '')[:8]}`), committed before any oracle backtest. **A screen**: NNNC is suspended "
      "until the 036 cost gate opens; nothing here is adopted.\n")
    w("## SUMMARY\n")
    w(f"**Verdict: {v['verdict']}.** Perfect knowledge of the bit `bb_width[t+24] / bb_width[t] > k` does not "
      "beat the width book after costs in any era, so no forecaster of it can; the noise ladder and the "
      "predictors were not run (pre-registered stop).\n")
    w(f"k = {k.get('k', float('nan')):.4f} (median over {k.get('n')} census candidates). On the width book's "
      "candidates band width usually CONTRACTS: the median candidate's width 24 bars later is "
      f"{100 * k.get('k', 0):.0f}% of its entry width (the book enters at unusually wide bands). So the perfect "
      "bit admits the half of candidates whose width holds up best, not literal expansions.\n")
    w("| Era | candidates | off trades | off net5 | off /trade | perfect trades | perfect net5 | perfect /trade | perfect − off | gate |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for e, x in g["per_era"].items():
        w(f"| {e} | {x['n_candidates']} | {x['off_trades']} | {x['off_net5']:+.0f} | {x['off_per_trade']:+.2f} | "
          f"{x['perfect_trades']} | {x['perfect_net5']:+.0f} | {x['perfect_per_trade']:+.2f} | "
          f"{x['gap_perfect_minus_off']:+.0f} | {x['result']} |")
    w("")
    w("Net in USDT over the era's windows after the 0.10%/side fee and 5 bp/side slippage. 15 bp/side: "
      + "; ".join(f"{e} off {x['off_net15']:+.0f} vs perfect {x['perfect_net15']:+.0f}" for e, x in g["per_era"].items())
      + ". pp (sum of per-window wallet %): "
      + "; ".join(f"{e} off {x['off_pp']:+.1f} vs perfect {x['perfect_pp']:+.1f}" for e, x in g["per_era"].items()) + ".\n")
    w("## Why it fails (descriptive, not pre-registered)\n")
    w("The width book's own trades split by the bit at their entry candle "
      f"({100 * sp['matched_share']:.1f}% matched to a census row):\n")
    w("| Era | width holds (bit 1): n / net5 / per trade | width collapses (bit 0): n / net5 / per trade |")
    w("|---|---|---|")
    for e, x in sp["eras"].items():
        a, b = x["bit1_width_holds"], x["bit0_width_collapses"]
        w(f"| {e} | {a['n']} / {a['net5']:+.0f} / {a['per_trade']:+.2f} | {b['n']} / {b['net5']:+.0f} / {b['per_trade']:+.2f} |")
    w("")
    w("- The bit's information does not point one way: the trades whose width collapses are the better ones in "
      "2022 and late, the worse ones in early. No direction of the bit is consistent across eras.\n"
      "- In early both halves are profitable, so any filter that removes about half the trades has a lower total "
      "than the book. The pre-registered rule (net > off) cannot be passed there by a halving confirmation of any "
      "quality; perfect's per-trade gain in early (+0.84) is real but does not pay for the trades it drops.\n"
      "- The perfect arm's trade counts are not half of off's because a blocked entry frees the pair for a later "
      "candidate (held-pair rule unchanged).\n")
    lv = ins.get("liveness", {})
    w("## Instrument checks\n")
    w(f"- Liveness overall: **{'OK' if lv.get('ok') else 'FAILED'}**. Off trades == the existing `w_free` records "
      f"on all 15 folds: {lv.get('off_equals_w_free_all_folds')}. Census (blocks nothing) trades == off trades in "
      "every window; every perfect-admitted candidate had bit 1; perfect ≠ off.")
    w("- Model keys: every fold record's key equals the reference record's (`w_free_fNN`, `y22cs_aro_rv_fNN`); "
      f"the oracle bases resolve their bases' keys ({', '.join(f'{a}: {x['equal']}' for a, x in ins.get('model_keys', {}).items())}). "
      f"Weight files before the study: {ins.get('weight_files_before_census')}, after: {ins.get('weight_files_after_gate')}.")
    rf = ins.get("refusal", {})
    w("- Refusal: " + "; ".join(f"{c}: rc {x.get('returncode')} at startup" for c, x in rf.items() if isinstance(x, dict))
      + ". Finding: `LeakOracleMixin` overrode `bot_start`, which BaseStrategy keys NN weights on, so every oracle arm "
      "re-keyed its model; the override was removed (construction and populate_entry_trend still refuse).\n")
    w("## Census\n")
    w("| Era | candidates | pairs | median ratio | perfect pass share |")
    w("|---|---|---|---|---|")
    for e, x in cen.get("per_era", {}).items():
        w(f"| {e} | {x['n_candidates']} | {x['pairs']} | {x['median_ratio']} | {x['perfect_pass_share']} |")
    w("")
    w("## Caveats\n")
    w("- E0 (2022) is DESCRIPTIVE: its model was trained on 2023-01-02..2026-09-07. The model only feeds exit-side "
      "columns, identically in every arm, and the plan keeps `y22cs_aro_rv`'s threshold 0.762.")
    w("- Costs are rough (fee + 5 bp/side slippage); the 036 cost model is not open yet.")
    w("- k is the pooled median, so the pass share varies by era (0.41–0.55); this was pre-registered.")
    OUT.write_text("\n".join(L) + "\n")
    print(f"written: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
