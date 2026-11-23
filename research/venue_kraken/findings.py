"""073 T020 (preregistration_phaseA.json A6): the venue-findings register, Kraken vs binance.us.

Status (A6, unchanged): RE-ESTABLISHED iff the finding's ORIGINAL rule passes on Kraken data; CHANGED iff same sign but
the rule fails; RETIRED iff the mechanism is absent or the sign reverses; PENDING iff it needs Phase B/C (or an arm not
yet run). Operationalisations this file adds, stated per row; NOT blind -- written after guards.json, audit.json and the tier verdict were read (disclosed): "sign reverses" = the effect has
the opposite sign in at least one half (so it is not "same sign"); a bar-level mechanism is "absent" iff it is at most
1% on every whitelist pair (stale prints) / of entries in every half (liquidity cap).
Inputs: results_gap/screen.json (gap.py), audit.json, guards.json, verdict_tiers.json, universe_stage1.json, and the
binance.us originals in research/xvenue/results/screen.json and research/pair_universe/stage1.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.findings
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
ABSENT = 0.01


def _j(p: Path) -> dict:
    return json.loads(p.read_text())


def gap_screen() -> dict:
    k, b = _j(HERE / "results_gap" / "screen.json"), _j(STRAT / "research" / "xvenue" / "results" / "screen.json")
    ic = {e: k["eras"][e]["T1_ic"]["gap_h1"] for e in ("early", "late")}
    net = {e: {h: v["net_bp"] for h, v in k["eras"][e]["T2_top_decile"]["all"].items()} for e in ("early", "late")}
    gross = {e: {h: v["gross_bp"] for h, v in k["eras"][e]["T2_top_decile"]["all"].items()} for e in ("early", "late")}
    absent = any(lo <= 0 <= hi for lo, hi in (ic[e]["ci"] for e in ic))
    reversed_ = any(ic[e]["ic"] < 0 for e in ic)
    status = ("RE-ESTABLISHED" if k["PROMISING"] else "RETIRED" if absent or reversed_ else "CHANGED")
    return {"id": "063_gap_screen", "finding": "global-venue price gap leads the US venue's next 1-8 bars (063)",
            "original_rule": "063 preregistration: T1 gap IC present in both eras AND T2 top-decile (fold-train cut) net of "
                             "30 bp round trip > 0 (Holm) in both eras -> PROMISING",
            "binanceus_result": {"T1_present_both": b["T1_present_both"], "PROMISING": b["PROMISING"],
                                 "note": "066 later showed the binance.us gap is mostly stale prints on zero-volume bars"},
            "kraken_result": {"T1_present_both": k["T1_present_both"], "PROMISING": k["PROMISING"], "ic_gap_h1": ic,
                              "top_decile_gross_bp": gross, "top_decile_net_bp": net},
            "status": status,
            "why": "IC present both eras (CI excludes 0, same sign) but the top decile's gross (13-23 bp) is below the 30 bp "
                   "round trip at every horizon" if status == "CHANGED" else None}


def gap_sizer() -> dict:
    return {"id": "065_068_gap_sizer", "finding": "Coinbase gap as a x1.333/x0.667 sizer on w_free_b150w (065), combined "
            "with the range-hit flag (068)", "original_rule": "061 sizer rule on a freqtrade arm (rank 1/11 vs placebos, "
            "-placebo CI > 0 in both halves)", "binanceus_result": "065 FAIL early_b only (late CI > 0); 068 FAIL early_b only",
            "kraken_result": None, "status": "PENDING",
            "why": "needs a Kraken sizer arm (frozen models, CPU) with a Kraken-vs-Coinbase gap table; the 063 screen on "
                   "Kraken (row 063_gap_screen) finds the gap's top-decile gross below costs"}


def stale_prints() -> dict:
    a = _j(HERE / "audit.json")
    g = _j(HERE / "guards.json")["books"]["w_free_b150w"]
    zv = {p: {"kraken": a[p]["kraken"]["zero_volume_share"], "binanceus": a[p]["binanceus"]["zero_volume_share"]} for p in a}
    jump = {p: {"kraken": a[p]["kraken"]["close_to_next_open_jump_bp_p99"],
                "binanceus": a[p]["binanceus"]["close_to_next_open_jump_bp_p99"]} for p in a}
    absent = all(v["kraken"] <= ABSENT for v in zv.values())
    status = "RETIRED" if absent else "CHANGED"
    return {"id": "stale_prints", "finding": "thin-pair zero-volume bars carry the previous close (stale prints); the "
            "signal-bar volume > 0 gate keeps the width book off them",
            "original_rule": "feedback_stale_prints_thin_pairs / 066: mechanism = zero-volume carried-forward bars "
                             f"(absent iff <= {ABSENT:.0%} on every whitelist pair)",
            "binanceus_result": {"zero_volume_share": {p: v["binanceus"] for p, v in zv.items()},
                                 "volume_gate_pass_share": {h: g["bus"][h]["cond_pass_share"]["volume"] for h in ("early", "late")}},
            "kraken_result": {"zero_volume_share": {p: v["kraken"] for p, v in zv.items()}, "jump_bp_p99": jump,
                              "volume_gate_pass_share": {h: g["krk"][h]["cond_pass_share"]["volume"] for h in ("early", "late")}},
            "status": status,
            "why": "much smaller on Kraken but present (ZEC 19% zero-volume bars); keep the volume gate" if status == "CHANGED" else None}


def liquidity_cap() -> dict:
    g = _j(HERE / "guards.json")["books"]
    share = {b: {v: {h: g[b][v][h]["cap_binding_share"] for h in ("early", "late")} for v in ("bus", "krk")} for b in g}
    absent = all(x <= ABSENT for b in share for x in share[b]["krk"].values())
    status = "RETIRED" if absent else "CHANGED"
    return {"id": "liquidity_cap", "finding": "the 1/10-candle quote-volume cap binds on most entries (binds before book depth)",
            "original_rule": f"guards.py: share of entries whose first order cost >= 0.98 x qv/10 (absent iff <= {ABSENT:.0%} "
                             "in every half of every book)",
            "binanceus_result": {b: s["bus"] for b, s in share.items()}, "kraken_result": {b: s["krk"] for b, s in share.items()},
            "status": status,
            "why": "binds far less on Kraken (cs_aro 12-14% vs 63-74%) but still on 1-56% of entries by book" if status == "CHANGED" else None}


def all3k() -> dict:
    t = _j(HERE / "verdict_tiers.json")
    eff = {h: round(t["cs_aro_all3k"][h]["pct_per_year_taker"] - t["cs_aro"][h]["pct_per_year_taker"], 2) for h in ("early", "late")}
    eff50 = {h: round(t["cs_aro_all3k_50k"][h]["pct_per_year_taker"] - t["cs_aro_50k"][h]["pct_per_year_taker"], 2)
             for h in ("early", "late")}
    ok = all(v > 0 for v in eff.values())
    rev = any(v < 0 for v in eff.values())
    status = "RE-ESTABLISHED" if ok else "RETIRED" if rev else "CHANGED"
    return {"id": "all3k_stake_to_cap", "finding": "staking up to the fillable cap (cs_aro_all3k, limit 3000 x w) beats cs_aro",
            "original_rule": "tb_model: cs_aro_all3k beats cs_aro in both halves (PASS, both seeds)",
            "binanceus_result": "PASS 114.17 vs cs_aro 59.95 (seed 2 replicates); slippage unmodelled",
            "kraken_result": {"all3k_minus_cs_aro_pct_per_year_at_tier_taker": eff, "same_at_50k": eff50},
            "status": status,
            "why": "beats cs_aro early but loses late at Kraken's tier fees (sign reverses late)" if status == "RETIRED" else None}


def rvol_guard() -> dict:
    g = _j(HERE / "guards.json")["books"]["cs_aro"]
    return {"id": "rvol_guard", "finding": "the rvol > 2 entry guard costs NNNC (-7.62 pp), so NNNC runs it off",
            "original_rule": "feedback_families_tune_independently: entry_rvol_threshold 2.0 vs off on a backtest arm",
            "binanceus_result": "rvol 2.0 -7.62 pp for NNNC -> off (-1)",
            "kraken_result": {"rvol_gt2_share_of_entries": {v: {h: g[v][h]["rvol_gt2_share_of_entries"] for h in ("early", "late")}
                                                            for v in ("bus", "krk")}},
            "status": "PENDING", "why": "needs an rvol-2.0 arm on krk_cs_aro; the guard would pass 12-17% of Kraken entries "
                                        "vs 31-36% on binance.us"}


def pair_universe() -> dict:
    k = _j(HERE / "universe_stage1.json")["folds"]
    return {"id": "070_pair_universe", "finding": "more profitable pairs than the current 10 for w_free (070)",
            "original_rule": "070 preregistration: stage 1 top-20 liquidity, stage 2 per-fold top-10 by trailing net vs the "
                             "current 10 and 10 random universes, both halves -> one freqtrade arm",
            "binanceus_result": "stage 1 done (5-7 of the current 10 per fold); stage 2 not built",
            "kraken_result": {"current_in_top20": {f: len(v["current_in_top"]) for f, v in k.items()},
                              "overlap_with_binanceus_top20": {f: len(v["overlap_with_binanceus"]) for f, v in k.items()}},
            "status": "PENDING", "why": "stage 2 needs signal tables for new pairs (after m1; Kraken-native models in Phase B)"}


def main() -> dict:
    rows = [gap_screen(), gap_sizer(), stale_prints(), liquidity_cap(), all3k(), rvol_guard(), pair_universe()]
    doc = {"rule": __doc__.split("\n\n")[0] + "\n" + __doc__.split("\n\n")[1], "rows": rows}
    (HERE / "findings_register.json").write_text(json.dumps(doc, indent=1) + "\n")
    return doc


if __name__ == "__main__":
    for r in main()["rows"]:
        print(f"{r['id']:22} {r['status']:15} {r.get('why') or ''}")
