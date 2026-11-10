"""050: report.md from the result files."""
from __future__ import annotations

import sys

from research.koopman_dmd import common as C


def f(x, fmt="+.2f"):
    return "–" if x is None else format(x, fmt)


def main() -> int:
    R = {n: C.read(C.RESULTS / f"{n}.json") for n in ("series", "stoprule", "projection", "quantities", "gates", "verdict")}
    v = R["verdict"]
    if not v:
        print("REFUSED: run verdict first")
        return 2
    L = ["# 050 Koopman / DMD on the gbb width book — report\n",
         f"Spec `specs/050-koopman-dmd/` (with `literature.md`); rule `preregistration.json` (commit `{v.get('rule_commit', '')[:8]}`). A screen; nothing adopted.\n",
         f"## SUMMARY\n\n**Verdict: {v['verdict']}**. Stop rule (does the non-linear lift add return information?): "
         f"**{v['stoprule_lift_adds_return_information']}**.\n"]
    sr = R["stoprule"]["by_era"]
    L.append("| era | R² next return: full K | AR(4) K | R² next squared return: full K | AR(1) of squares |")
    L.append("|---|---|---|---|---|")
    for e, r in sr.items():
        L.append(f"| {e} | {f(r['r2_return_full'], '+.4f')} | {f(r['r2_return_ar4'], '+.4f')} | {f(r['r2_sq_full'], '+.3f')} | {f(r['r2_sq_ar1'], '+.3f')} |")
    L.append("\nThe 10-observable lifted operator forecasts WORSE than zero and than the returns-only AR(4) (it overfits its "
             "10-day forgetting window). EDMD on a fixed dictionary is a ridge VAR(1); here the lift adds no information.\n")
    L.append("## (a) Projection (K^k) vs AR(4)\n\n| k | BA full K E0 / early / late | BA AR(4) | split pass |\n|---|---|---|---|")
    for k, r in R["projection"]["rows"].items():
        L.append(f"| {k} | " + " / ".join(f(r['k']['ba'][e], '.3f') for e in C.ERAS) + " | "
                 + " / ".join(f(r['ar']['ba'][e], '.3f') for e in C.ERAS) + f" | {r['k']['split']['pass']} |")
    q = R["quantities"]
    L.append("\n## (b) Spectral quantities vs baselines (047 stage-1)\n")
    L.append("| quantity | raw late (p99) | raw E0 (p99) | strat late (p99) | strat E0 (p99) | ρ atr | ρ RV96 | partial ρ(net, q | atr) E0/early/late | pass |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for k, r in sorted(q["rows"].items(), key=lambda kv: -(kv[1].get("stat") or 0)):
        pr = r["partial_rho_net_given_atr"]
        L.append(f"| `{k}` | {f(r['gain']['late'])} ({f(r['p99_raw']['late'])}) | {f(r['gain']['E0'])} ({f(r['p99_raw']['E0'])}) | "
                 f"{f(r['sgain']['late'])} ({f(r['p99_strat']['late'])}) | {f(r['sgain']['E0'])} ({f(r['p99_strat']['E0'])}) | "
                 f"{r['rho'].get('atr_pct_roll')} | {r['rho'].get('b_rv96')} | {pr.get('E0')} / {pr.get('early')} / {pr.get('late')} | "
                 f"{'**PASS**' if r['pass'] else 'raw' if r['pass_raw'] else '–'} |")
    L.append("\nThe dominant mode is almost always REAL (the persistent MA-spread observable), so `k_dom_log_period` is degenerate. "
             "The volatility-mode amplitude, the literature's priority quantity, passes late but not E0.\n")
    g = R["gates"]
    L.append("## (c) Eigenvalue gates (045 stage-3, side ON)\n\n| gate | kept E0 / early / late | gain E0 / early / late | pass |\n|---|---|---|---|")
    for k, r in g["rows"].items():
        L.append(f"| `{k}` | " + " / ".join(f(r['kept_share'][e], '.3f') for e in C.ERAS) + " | "
                 + " / ".join(f(r['gain'][e]) for e in C.ERAS) + f" | {r['pass']} |")
    L.append("\nThe source's rule (dominant |λ| ≥ 1 with Im > 0) never fires on this estimator. Eigenvalues carry no direction, "
             "and conjugate pairs make the sign of Im arbitrary; the rule is ill-posed (literature).\n")
    L.append("## Not tested\n")
    for k, why in v["not_tested"].items():
        L.append(f"- {k}: {why}")
    L.append("\n## Tools\n\n- Plot: `zsh user_data/strategies/scripts/plot_strat.sh -c user_data/strategies/config/config_wf.json -n 14 "
             "StateFilters KD_KoopmanPlot SOL/USDT` (venv active).\n- Unit circle: `python -m research.koopman_dmd.unitcircle "
             "--pair SOL --days 14` → `results/unitcircle_SOL.html`.\n")
    L.append(f"Library `utils/KoopmanDMD.py`: online forgetting EDMD; all pairs in {R['series'].get('total_seconds')} s; one-candle ~0.1 ms.")
    (C.HERE / "report.md").write_text("\n".join(L) + "\n")
    print("written report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
