"""049: report.md from params / series / frontier / projection / quantities / gates / verdict."""
from __future__ import annotations

import sys

from research.nonlinear_noisy import common as C

OUT = C.HERE / "report.md"


def f(x, fmt="+.2f"):
    return "–" if x is None else format(x, fmt)


def main() -> int:
    R = {n: C.read(C.RESULTS / f"{n}.json") for n in ("params", "series", "frontier", "projection", "quantities", "gates", "verdict")}
    v = R["verdict"]
    if not v:
        print("REFUSED: run verdict first")
        return 2
    L = []
    w = L.append
    w("# 049 non-linear-noisy — state-space filters on the gbb width book: report\n")
    w(f"Spec `specs/049-non-linear-noisy/`; literature `literature.md`; rule `preregistration.json` (commit "
      f"`{v.get('rule_commit', '')[:8]}`), committed before any screen statistic. **A screen**: offline, nothing adopted.\n")
    w(f"## SUMMARY\n\n**Verdict: {v['verdict']}**" + (": " + ", ".join(f"`{c['name']}` ({c['label']})" for c in v["candidates"])
                                                    if v["candidates"] else "") + "\n")
    cl = v["claims"]
    fr = R["frontier"]
    w(f"- **Claim 1 (Kalman-filtered EMAs give far fewer false crossovers)**: {'HOLDS' if cl['1_kalman_emas_fewer_false_crossings']['holds'] else 'does NOT hold'} "
      f"— families passing at matched lag: {[k for k, x in cl['1_kalman_emas_fewer_false_crossings']['families'].items() if x] or 'none'}. "
      "Also: the 2021 MLE of the local-trend model puts the measurement noise at ~0 on every pair, so the likelihood-optimal Kalman "
      "filter at 15 m is the identity; smoothing is a tuning choice exactly like an EMA span.")
    c2 = cl["2_velocity_anticipates_crossings"]
    w(f"- **Claim 2 (filter velocity anticipates crossings)**: {'HOLDS' if c2['holds'] else 'does NOT hold'} — share of 047 rows where the "
      f"projection beats 047's mechanical forecaster: {c2['share_rows_better']}; survivor BA {c2['survivor_ba']} vs break-even 0.666, "
      f"split pass {c2['survivor_split_pass']}.")
    c3 = cl["3_slope_certainty_regime_filter"]
    w(f"- **Claim 3 (slope with certainty as a long-only regime filter)**: {'HOLDS' if c3['holds'] else 'does NOT hold'} — gate candidates "
      f"{c3['gate_candidates'] or 'none'}.")
    q = R["quantities"]
    w(f"- **Present-state quantities (sizer leads)**: {q.get('passed') or 'none'} pass; baselines passing: {q.get('baselines_pass')}.\n")
    w("## Library and parameters\n")
    w(f"`utils/StateFilters.py`: causal rolling filters (Kalman level/trend/accel, robust, adaptive, IMM, BOCPD, Hamilton MS variance, "
      f"TV beta, particle filter). All filters on all 11 pairs' full history: {R['series'].get('total_seconds')} s; one-candle update ~0.01 ms. "
      f"2021 fits: qualified {R['params'].get('qualified')} (others pooled).\n")
    w("## (a) Whipsaw frontier (`results/frontier.html`)\n")
    w("| family | era | EMA lag (span 6 / 12 / 24) | EMA false rate | family false rate at that lag | relative reduction |")
    w("|---|---|---|---|---|---|")
    for fam, x in fr.get("claim1", {}).items():
        for e, byspan in x["by_era"].items():
            w(f"| {fam} | {e} | " + " / ".join(f(s['ema_lag'], '.1f') for s in byspan.values()) + " | "
              + " / ".join(f(s['ema_false'], '.3f') for s in byspan.values()) + " | "
              + " / ".join(f(s['family_false_at_lag'], '.3f') for s in byspan.values()) + " | "
              + " / ".join(f(s['rel_reduction'], '+.1%') for s in byspan.values()) + " |")
    pj = R["projection"]
    w("\n## (b) Projected crossings vs 047's mechanical forecaster\n")
    w(f"Rows where the Kalman projection's BA beats 047's mechanical BA: {pj.get('share_rows_projection_better')} "
      f"(of {pj.get('n_rows')}). Survivor `{pj.get('survivor', {}).get('key')}`: BA {pj.get('survivor', {}).get('ba')}, "
      f"split gain {pj.get('survivor', {}).get('gain')} vs p95 {pj.get('survivor', {}).get('null_p95')}, pass {pj.get('survivor', {}).get('pass')}.\n")
    w("## (c) Present-state quantities (047 stage-1 rule)\n")
    ctl = q.get("controls", {})
    w(f"Controls: positive fwd_ret(24) raw late {f(ctl.get('positive_fwd24', {}).get('gain', {}).get('late'))} / E0 "
      f"{f(ctl.get('positive_fwd24', {}).get('gain', {}).get('E0'))} (pass {ctl.get('positive_fwd24', {}).get('pass_raw')}); random pass "
      f"{ctl.get('random', {}).get('pass')}.\n")
    w("| quantity | side | raw late (p99) | raw E0 (p99) | strat late (p99) | strat E0 (p99) | ρ atr | ρ burst | within-burst late / E0 | pass |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for k, r in sorted(q.get("rows", {}).items(), key=lambda kv: -(kv[1].get("stat") or 0)):
        w(f"| `{k}` | {r['kept_side']} | {f(r['gain']['late'])} ({f(r['p99_raw']['late'])}) | {f(r['gain']['E0'])} ({f(r['p99_raw']['E0'])}) | "
          f"{f(r['sgain']['late'])} ({f(r['p99_strat']['late'])}) | {f(r['sgain']['E0'])} ({f(r['p99_strat']['E0'])}) | "
          f"{f(r.get('rho_atr'), '+.2f')} | {f(r.get('rho_burst'), '+.2f')} | {f(r['gain_within_burst_strata'].get('late'))} / "
          f"{f(r['gain_within_burst_strata'].get('E0'))} | {'**PASS**' if r['pass'] else 'raw' if r['pass_raw'] else '–'} |")
    g = R["gates"]
    w("\n## (d) Bear gates (045 stage-3 rule, side ON)\n")
    w("| gate | kept E0 / early / late | gain E0 / early / late | p95 E0 / early / late | E0 loss avoided | 2023–26 forgone | pass | candidate |")
    w("|---|---|---|---|---|---|---|---|")
    for k, r in g.get("rows", {}).items():
        w(f"| `{k}` | " + " / ".join(f(r['kept_share'][e], '.2f') for e in C.ERAS) + " | "
          + " / ".join(f(r['gain'][e]) for e in C.ERAS) + " | " + " / ".join(f(r['null_p95'][e]) for e in C.ERAS)
          + f" | {r['e0_loss_avoided_usdt']} | {r['gain_forgone_2023_26_usdt']} | {'PASS' if r['pass'] else '–'} | {'**yes**' if r['candidate'] else '–'} |")
    w("\n## Visualization\n")
    w("`zsh user_data/strategies/scripts/plot_strat.sh -c user_data/strategies/config/config_wf.json -n 14 StateFilters SF_FilterPlot SOL/USDT` "
      "(venv active): close, Kalman level, raw vs filtered EMA(6/48) crossings; velocity ±2σ; raw vs filtered MACD with projected "
      "crossings; IMM; surprise; BOCPD; MS / particle-filter vol regime; beta to BTC. Frontier: `results/frontier.html`.\n")
    w("## Caveats\n")
    w("- Offline splits ignore re-sequencing; E0 is descriptive for the model (Y22 exits).")
    w("- The literature review's citations are largely from recall (flagged in literature.md).")
    w("- Six pairs use pooled 2021 parameters (no 2021 data of their own).")
    if (C.HERE / "ERRATUM.md").exists():
        L.append((C.HERE / "ERRATUM.md").read_text())
    OUT.write_text("\n".join(L) + "\n")
    print(f"written: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
