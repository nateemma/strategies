"""043 T032: write research/leak_oracle/report.md from verdict.json, cells.json, achievable.json,
census.json, instrument.json and causality.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.leak_oracle.report
"""
from __future__ import annotations

import json
import sys

from research.leak_oracle import common as C

OUT = C.HERE / f"report{C.SFX}.md"


def _j(p):
    return json.loads(p.read_text()) if p.exists() else {}


def fmt(x, d=3):
    return "—" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def bar(v, lo, hi, width=28):
    if v is None or hi <= lo:
        return ""
    pos = int(round((v - lo) / (hi - lo) * width))
    zero = int(round((0 - lo) / (hi - lo) * width)) if lo < 0 < hi else None
    s = [" "] * (width + 1)
    if zero is not None:
        s[zero] = "|"
    s[max(0, min(width, pos))] = "●"
    return "".join(s)


def main(argv=None) -> int:
    v = _j(C.RESULTS / "verdict.json")
    cells = _j(C.RESULTS / "cells.json")
    ach = _j(C.RESULTS / "achievable.json")
    cen = _j(C.RESULTS / "census.json")
    ins = _j(C.INSTRUMENT)
    cau = _j(C.CAUSALITY)
    if not v:
        print("REFUSED: run research.leak_oracle.verdict first")
        return 2
    L = []
    w = L.append
    w("# 043 Degraded-oracle sweep — report" + (f" (variant: {C.VARIANT})" if C.VARIANT else "") + "\n")
    if C.VARIANT:
        w(f"**Exploratory variant `{C.VARIANT}`** ({C.VARIANT_PREREG.name}): the same rule, applied to "
          f"`{C.BASE_CLASS}`. The instrument checks below that name Ichimoku_LO (byte identity, refusal, "
          "liveness, causality) were run on the base study and carry over (same mixin, one parameter changed).\n")
    w("Spec: `specs/043-degraded-oracle-sweep/`. Rule: `preregistration.json` (commit "
      f"`{v.get('rule_commit', '')[:8]}`), committed before any oracle backtest.\n")
    w("## SUMMARY\n")
    w(f"**Verdict: {v['verdict']}**. Under the pre-registered rule, BUILD would only license a separate predictor "
      "feature that must itself pass on backtest P&L. It is never adoption.\n")
    w("| Era | Break-even BA (magnitude, governs) | Break-even BA (flip) | Best achievable BA (predictor) | Gap |")
    w("|---|---|---|---|---|")
    for e in C.ERAS:
        p = v["per_era"][e]
        w(f"| {e} | {fmt(p['B_magnitude'])} | {fmt(p['B_flip'])} | {fmt(p['A_best'])} ({p['best_predictor']}) | {fmt(p['gap'])} |")
    w("")
    w("Net P&L is in USDT summed over the era's windows, after the backtest's 0.10%/side fee and 5 bp/side "
      "slippage (30 bp round trip). BA = balanced accuracy of the confirmation bit on candidate bars.\n")

    w("## Instrument checks\n")
    ic = v["instrument_checks"]
    w(f"Overall: **{'OK' if ic['ok'] else 'FAILED'}** (read before any mid-level result).\n")
    w("| Era | perfect BA | perfect ≠ off | flip p=0.5 BA (5 seeds) | flip-0.5 − off net/trade, day-block 95% CI (amended) | original ±2 seed-SE check |")
    w("|---|---|---|---|---|---|")
    for e, x in ic["eras"].items():
        lo, hi = x["flip50_per_trade_diff_ci95"]
        w(f"| {e} | {x['perfect_BA']} | {x['perfect_differs_from_off']} | {', '.join(f'{b:.3f}' for b in x['flip50_BA'])} | "
          f"{x['flip50_per_trade_diff']:+.3f} [{lo:+.2f}, {hi:+.2f}] ({'ok' if x['flip50_per_trade_ok'] else 'FAIL'}) | "
          f"{x['flip50_per_trade_net_mean']:+.3f} ± {x['flip50_per_trade_se']:.3f} vs {x['off_per_trade_net']:+.3f}: "
          f"{'pass' if x['flip50_per_trade_ok_ORIGINAL'] else '**FAIL**'} |")
    w("")
    w("**Amendment** (`preregistration_amend1.json`, committed before any mid-level arm ran): the original "
      "per-trade tolerance (±2 SE across the 5 seeds) FAILED in the early era. The diagnosis found the noise independent "
      "of outcome (corr(u, r) = 0.0095) and the seed SE (~0.05 USDT) blind to trade sampling noise (trade-level "
      "SE ~0.6 USDT; the five seeds thin one shared candidate set). The early gap was ~0.4 trade-level SE. The check "
      "was replaced by a day-block bootstrap CI of the difference. The verdict rule is unchanged.\n")
    bi, rf, lv = ins.get("byte_identity", {}), ins.get("refusal", {}), ins.get("liveness", {})
    w(f"- Byte identity (SC-001): Ichimoku vs Ichimoku_LO (off), {bi.get('timerange')}: **{bi.get('result')}**, "
      f"{bi.get('n_trades')} trades; off wrote no sink.")
    pdr = rf.get("perfect_dry_run", {})
    w(f"- Refusal (SC-002): dry-run of the perfect arm exited at startup (rc {pdr.get('returncode')}): "
      f"`{(pdr.get('message') or '')[:140]}`. {rf.get('finding', '')}")
    w(f"- Liveness (SC-003), {lv.get('timerange')}: trades {lv.get('n_trades')}; perfect ≠ off: "
      f"{lv.get('perfect_trade_set_differs_from_off')}; perfect entries with bit 1: "
      f"{lv.get('perfect_entered_trades_with_bit1')}/{lv.get('n_trades', {}).get('perfect')}; flip same-seed identical: "
      f"{lv.get('flip_same_seed_identical')}.")
    if ins.get("reuse"):
        r = ins["reuse"]
        w(f"- Reuse (SC-007): {r.get('summary')}")
    w(f"- Causality: lookahead-analysis on Ichimoku_LO (off): has_bias = {cau.get('Ichimoku_LO', {}).get('has_bias')}; "
      f"perfect arm: {cau.get('Ichimoku_LO_perfect', {}).get('result')} in run mode "
      f"{cau.get('Ichimoku_LO_perfect', {}).get('run_mode')} (the guard holding; see causality.json).\n")

    for model in ("magnitude", "flip"):
        w(f"## Break-even curve — {model} noise\n")
        for e in C.ERAS:
            lv_ = v["per_era"][e][model]["levels"]
            nets = [s["net_mean"] for s in lv_] + [cells["off"]["eras"][e].get("net5", 0.0)]
            lo, hi = min(nets + [0.0]), max(nets + [0.0])
            off = cells["off"]["eras"][e]
            w(f"**{e}** — off: {off['n_trades']} trades, net {fmt(off.get('net5'), 1)}; B = {fmt(v['per_era'][e][model]['B'])}\n")
            w("```")
            w(f"{'level':10s} {'BA':>6s} {'trades':>7s} {'net mean':>9s} {'± SE':>7s} {'vs off':>8s} pass  {lo:+.0f} … {hi:+.0f}")
            for s in lv_:
                w(f"{s['prefix']:10s} {fmt(s['BA']):>6s} {s['trades_mean']:7.0f} {s['net_mean']:9.1f} {s['net_se']:7.1f} "
                  f"{s['diff_mean']:+8.1f} {'yes ' if s['passes'] else 'no  '}  {bar(s['net_mean'], lo, hi)}")
            w("```\n")

    w("## Achievable skill (causal predictors, candidate bars)\n")
    w("| Predictor | " + " | ".join(f"{e} BA [95% CI]" for e in C.ERAS) + " | pass rate (late) | small-move error share (late) |")
    w("|---|" + "---|" * (len(C.ERAS) + 2))
    for p, r in ach.get("predictors", {}).items():
        cellsx = [f"{fmt(r[e]['BA'])} [{fmt(r[e]['ci95'][0])}, {fmt(r[e]['ci95'][1])}]" for e in C.ERAS]
        w(f"| {p} | " + " | ".join(cellsx) + f" | {fmt(r['late'].get('pass_rate'))} | {fmt(r['late'].get('small_move_error_share'))} |")
    w("")
    w("Noise models' small-move (lowest |r| tercile) error share at each calibrated BA: "
      + ", ".join(f"{k} {fmt(x)}" for k, x in ach.get("noise_model_small_move_error_share", {}).items()) + ".\n")
    w("## Replay check (FR-014, descriptive)\n")
    w("| Era | logistic BA | trades | realised net | curve net at that BA | flag |")
    w("|---|---|---|---|---|---|")
    for e in C.ERAS:
        r = v["per_era"][e].get("replay")
        if r:
            w(f"| {e} | {fmt(r['BA'])} | {r['n_trades']} | {fmt(r['net'], 1)} | {fmt(r['curve_net_at_BA'], 1)} ± "
              f"{fmt(r['curve_se_at_BA'], 1)} | {'MAPPING DOES NOT HOLD' if r['flag'] else 'consistent'} |")
        else:
            w(f"| {e} | — | — | — | — | not run |")
    w("")
    rl = cells.get("replay_logistic", {}).get("eras", {})
    lg = ach.get("predictors", {}).get("logistic", {})
    if rl and lg:
        w("Why a BA → net mapping can fail: the noise arms pass about half of the candidates, but a real predictor "
          "sets its own pass rate. So total net also scales with how many trades the predictor lets through. "
          "Per trade (5 bp net), replay vs off: "
          + "; ".join(f"{e} {rl[e].get('net5_per_trade', float('nan')):+.2f} vs {cells['off']['eras'][e].get('net5_per_trade', float('nan')):+.2f} "
                      f"(pass rate {fmt(lg.get(e, {}).get('pass_rate'), 2)})" for e in C.ERAS if e in rl) + ".\n")
    w("## Trade counts per cell (5 bp net)\n")
    w("| Arm | " + " | ".join(f"{e} trades / net" for e in C.ERAS) + " |")
    w("|---|" + "---|" * len(C.ERAS))
    for tag, c in cells.items():
        w(f"| {tag} | " + " | ".join(f"{c['eras'][e]['n_trades']} / {fmt(c['eras'][e].get('net5'), 1)}" for e in C.ERAS) + " |")
    w("")
    run1 = _j(C.RESULTS / "verdict_run1_gapped_1h.json")
    if not C.VARIANT and run1:
        w("## Data amendment 2: re-run on backfilled 1 h data\n")
        w("`preregistration_amend2_data.json`: the first run used 1 h data that started 2024-04-28 for AAVE, BCH, "
          "DOT, NEAR and ZEC, so the 1 h trend filter dropped those pairs before then (E0 had 4 pairs). The 1 h "
          "and 4 h data were backfilled and the whole base study re-run under the same rule and calibration. "
          "The first run's verdict is kept in `results/verdict_run1_gapped_1h.json`.\n")
        w("| Era | B magnitude run 1 → run 2 | B flip run 1 → run 2 | A best run 1 → run 2 |")
        w("|---|---|---|---|")
        for e in C.ERAS:
            a, b = run1["per_era"][e], v["per_era"][e]
            w(f"| {e} | {fmt(a['B_magnitude'])} → {fmt(b['B_magnitude'])} | {fmt(a['B_flip'])} → {fmt(b['B_flip'])} | "
              f"{fmt(a['A_best'])} → {fmt(b['A_best'])} |")
        w(f"\nVerdict run 1: {run1['verdict']}; run 2: {v['verdict']}.\n")
    if C.VARIANT:
        w("## Correction\n")
        w("The first nohtf report (commit 4f03de61) read 8 incomplete plans (flip p30/p35, failed backtests while the "
          "exchange was unreachable) and an achievable-skill null control that rotated labels instead of the "
          "pre-registered day-block permutation. Both are fixed: the failed folds were re-run, the verdict now refuses "
          "any cell with missing windows, and the null permutes day blocks. B_flip changed (0.798 / 0.697 / 0.702 → "
          "the values above); the governing magnitude B and the verdict did not. This variant never loads 1 h data, "
          "so the backfill does not affect it.\n")
    w("## Caveats\n")
    if cen.get("caveat_htf_data_gap"):
        w(f"- {cen['caveat_htf_data_gap']}")
    w("- The original leaky rule predates the repo history; the standard Chikou confirmation "
      "(close[t+26] > close[t]) was re-created.")
    w("- Costs are rough (fee + 5 bp/side slippage); the 036 cost model is not open yet. 15 bp/side sensitivity is "
      "in cells.json (`net15`).")
    w("- The early/late halves are adjacent; E0 (2022) is the distant era (9 pairs with 2022 data).")
    OUT.write_text("\n".join(L) + "\n")
    print(f"written: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
