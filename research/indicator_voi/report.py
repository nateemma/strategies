"""045 T019: write research/indicator_voi/report.md from verdict, instrument, stage 1-3.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.indicator_voi.report
"""
from __future__ import annotations

import json
import sys

import numpy as np

from research.indicator_voi import common as C

OUT = C.HERE / "report.md"


def _j(n):
    p = C.RESULTS / n if not str(n).startswith("/") else n
    return json.loads(p.read_text()) if p.exists() else {}


def _f(x, fmt="+.2f"):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, fmt)


def main() -> int:
    v, ins, s1, s2, s3 = (_j("verdict.json"), _j("instrument.json"), _j("stage1.json"), _j("stage2.json"), _j("stage3.json"))
    if not v:
        print("REFUSED: run research.indicator_voi.verdict first")
        return 2
    cols1, cols2, cols3 = s1["columns"], s2.get("columns", {}), s3.get("columns", {})
    scored = {c: r for c, r in cols1.items() if "excluded" not in r}
    surv = s1["survivors"]
    L = []
    w = L.append
    w("# 045 Indicator value-of-information screen on the gbb width book — report\n")
    w("Spec: `specs/045-indicator-voi-screen/`. Rule: `preregistration.json` (commit "
      f"`{v.get('rule_commit', '')[:8]}`), committed before stage 1 read any P&L. **A screen**: NNNC is suspended "
      "until the 036 cost gate opens; no backtest was run and nothing is adopted.\n")

    # ------------------------------------------------------------ summary
    best_p = {e: sorted(((cols2[c]["P"]["ba"][e], c) for c in cols2 if "P" in cols2[c] and cols2[c]["P"]["ba"][e] is not None),
                        reverse=True) for e in C.ERAS}
    w("## SUMMARY\n")
    w(f"**Verdict: {v['verdict']}**" + (f" — {', '.join(v['candidates'])}" if v["candidates"] else "") + ".\n")
    w(f"- **Whose future is worth knowing**: {len(surv)} of {s1['n_scored']} scored columns pass stage 1 "
      f"(expected by chance ≈ {s1['expected_false_passes']}). Almost all of them are the trade's own price move in "
      "another form: the median |Spearman| of their 24-bar change with the trade's forward 24-bar return is "
      f"{np.median([abs(scored[c]['spearman_fwd']) for c in surv]):.2f}. Knowing a moving average or band level 6 h "
      "ahead is knowing the return.")
    w(f"- **Whose future can be forecast**: the persistence ranking is led by "
      + "; ".join(f"{e}: " + ", ".join(f"`{c}` {b:.3f}" for b, c in best_p[e][:3]) for e in C.ERAS)
      + " (balanced accuracy on the book's trades).")
    if s3:
        n_any = sum(1 for c in cols3.values() if c["candidate"])
        w(f"- **Can a forecast keep the value**: {n_any} of {s3['n_survivors']} survivors keep it in every era under "
          "some causal forecaster (stage 3).")
    w("- Why the lists differ: the valuable futures are directional, and a column's direction 6 h ahead is as hard "
      "to forecast as price (038); the forecastable futures are smooth or volatility-like columns, whose change is "
      "mostly their current state and carries little about the trade.\n")

    # ------------------------------------------------------------ instrument
    a, b = ins.get("a_cache_equals_census", {}), ins.get("b_split_reproduced", {})
    c_, d_ = ins.get("c_positive_control_passes", {}), ins.get("d_placebo_fails", {})
    w("## Instrument checks\n")
    w(f"- (a) cache band-width bit vs 044 census bit: {a.get('bit_agreement')} agreement on {a.get('n_matched')} candidates "
      f"(values within 1e-4: {a.get('value_close_1e-4')}) — {'OK' if a.get('ok') else 'FAILED'}.")
    un = b.get("eras", {}).get("E0", {}).get("cache_unmatched", {})
    w(f"- (b) 044's descriptive split reproduced exactly from the census bit, and the cache bit gives the same split on "
      f"the same trades — {'OK' if b.get('ok') else 'FAILED'}. {un.get('n', 0)} E0 trades ({un.get('pairs')}, "
      f"net5 {un.get('net5')}) sit on the cache's warm-up bars and are unmatched in every column (amended before registration).")
    w(f"- (c) positive control (forward return): gain late {_f(c_.get('gain', {}).get('late'))} vs p99 "
      f"{_f(c_.get('null_p99', {}).get('late'))}, E0 {_f(c_.get('gain', {}).get('E0'))} vs {_f(c_.get('null_p99', {}).get('E0'))} — "
      f"{'PASS' if c_.get('ok') else 'FAILED'}.")
    w(f"- (d) placebo: gain late {_f(d_.get('gain', {}).get('late'))} vs p99 {_f(d_.get('null_p99', {}).get('late'))}, "
      f"E0 {_f(d_.get('gain', {}).get('E0'))} vs {_f(d_.get('null_p99', {}).get('E0'))} — {'fails as required' if d_.get('ok') else 'PASSED (bad)'}.\n")

    # ------------------------------------------------------------ stage 1
    w("## Stage 1 — value of the future (per trade, USDT net5)\n")
    excl = {}
    for r in cols1.values():
        if "excluded" in r:
            excl[r["excluded"]] = excl.get(r["excluded"], 0) + 1
    w(f"{s1['n_value_columns']} value columns: {s1['n_scored']} scored, excluded {excl}. Gain = mean net5 of the "
      "kept half minus the era's book mean per trade; direction d chosen on early. Book per trade: "
      "E0 −3.04, early +7.96, late +2.59.\n")
    w("Top 20 by the pre-registered statistic (lower null rank of late/E0):\n")
    w("| Column | tag | d | early | late (p99) | E0 (p99) | ρ fwd | stratified late / E0 |")
    w("|---|---|---|---|---|---|---|---|")
    for c in s1["top20"]:
        r = scored[c]
        w(f"| `{c}` | {r['tag']} | {r['direction']} | {_f(r['gain']['early'])} | {_f(r['gain']['late'])} ({_f(r['null_p99']['late'])}) | "
          f"{_f(r['gain']['E0'])} ({_f(r['null_p99']['E0'])}) | {_f(r['spearman_fwd'])} | "
          f"{_f(r['stratified_gain']['late'])} / {_f(r['stratified_gain']['E0'])} |")
    w("")
    low = sorted(surv, key=lambda c: abs(scored[c]["spearman_fwd"]))[:12]
    w("Survivors least tied to the trade's own direction (lowest |ρ fwd|; descriptive):\n")
    w("| Column | tag | ρ fwd | gain early / late / E0 | stratified early / late / E0 |")
    w("|---|---|---|---|---|")
    for c in low:
        r = scored[c]
        w(f"| `{c}` | {r['tag']} | {_f(r['spearman_fwd'])} | {_f(r['gain']['early'])} / {_f(r['gain']['late'])} / {_f(r['gain']['E0'])} | "
          f"{_f(r['stratified_gain']['early'])} / {_f(r['stratified_gain']['late'])} / {_f(r['stratified_gain']['E0'])} |")
    w(f"\nSurvivor groups (|ρ| > 0.95 between their changes): {len(s1['survivor_groups'])} groups; largest sizes "
      f"{[len(g) for g in s1['survivor_groups'][:8]]}.\n")

    # ------------------------------------------------------------ stage 2
    w("## Stage 2 — forecastability (balanced accuracy on the book's trades)\n")
    w("Most forecastable by persistence (descriptive; mean BA over the three eras):\n")
    rank = sorted(((np.mean([cols2[c]["P"]["ba"][e] for e in C.ERAS if cols2[c]["P"]["ba"][e] is not None]), c)
                   for c in cols2 if "P" in cols2[c]), reverse=True)
    w("| Column | tag | P BA E0 / early / late | stage 1 |")
    w("|---|---|---|---|")
    for m, c in rank[:25]:
        ba = cols2[c]["P"]["ba"]
        st = "pass" if c in surv else "fail"
        w(f"| `{c}` | {scored.get(c, {}).get('tag')} | {_f(ba['E0'], '.3f')} / {_f(ba['early'], '.3f')} / {_f(ba['late'], '.3f')} | {st} |")
    w("")
    w("Stage-1 selection: persistence vs challengers (skill = challenger BA − persistence BA):\n")
    w("| Column | P BA E0/early/late | skill I | skill N |")
    w("|---|---|---|---|")
    sel = [c for c in s1["selection_stage2"] if c in cols2]
    sel = sorted(sel, key=lambda c: abs(scored[c]["spearman_fwd"]))[:30]
    for c in sel:
        r = cols2[c]
        ba = r.get("P", {}).get("ba", {})
        si, sn = r.get("skill_I", {}), r.get("skill_N", {})
        w(f"| `{c}` | {_f(ba.get('E0'), '.3f')}/{_f(ba.get('early'), '.3f')}/{_f(ba.get('late'), '.3f')} | "
          f"{'/'.join(_f(si.get(e), '+.3f') for e in C.ERAS)} | {'/'.join(_f(sn.get(e), '+.3f') for e in C.ERAS)} |")
    w("\n(30 selection columns least tied to direction shown; all are in `results/stage2.json`.)\n")

    # ------------------------------------------------------------ stage 3
    w("## Stage 3 — value kept by a causal forecast\n")
    if cols3:
        best = []
        for c, r in cols3.items():
            for fc, x in r["forecasters"].items():
                g = [x["gain"][e] for e in C.ERAS]
                if all(gi is not None for gi in g):
                    best.append((min(g), c, fc, x))
        best.sort(reverse=True)
        w("Best 15 survivor × forecaster by the worst era's gain:\n")
        w("| Column | forecaster | gain E0 / early / late | p95 E0 / early / late | pass |")
        w("|---|---|---|---|---|")
        for _, c, fc, x in best[:15]:
            w(f"| `{c}` | {fc} | {'/'.join(_f(x['gain'][e]) for e in C.ERAS)} | {'/'.join(_f(x['null_p95'][e]) for e in C.ERAS)} | {x['pass']} |")
        w("")
    for c in v["candidates"]:
        ba, r3 = cols2.get(c, {}).get("P", {}).get("ba", {}), cols3[c]["forecasters"]
        w(f"### Candidate `{c}`\n")
        w(f"- Persistence BA E0/early/late {'/'.join(_f(ba.get(e), '.3f') for e in C.ERAS)}; challenger skill "
          f"I {'/'.join(_f(cols2[c].get('skill_I', {}).get(e), '+.3f') for e in C.ERAS)}, "
          f"N {'/'.join(_f(cols2[c].get('skill_N', {}).get(e), '+.3f') for e in C.ERAS)}; passing forecasters "
          f"{[fc for fc, x in r3.items() if x['pass']]}.")
        g1 = scored[c]
        w(f"- Stage 1 gain E0/early/late at 5 bp {'/'.join(_f(g1['gain'][e]) for e in C.ERAS)}, at 15 bp "
          f"{'/'.join(_f(g1['gain15'][e]) for e in C.ERAS)}; kept {'/'.join(str(g1['n_kept'][e]) for e in C.ERAS)} "
          f"of {'/'.join(str(g1['n'][e]) for e in C.ERAS)} trades; ρ fwd {_f(g1['spearman_fwd'])}.")
        if ba and min(ba.values()) >= 0.95:
            w("- The forecast is the column's **present state** (persistence on c[t], c[t]−c[t−24] alone reaches "
              "BA ≥ 0.95): the value is in knowing where the column is now, not where it will be. A follow-up "
              "is a present-state split or sizer of the book, not a forecaster.")
        w("")
    w("## Caveats\n")
    w("- Offline splits ignore re-sequencing: in a backtest a blocked entry frees its pair for a later candidate "
      "(044: perfect-arm counts were not half of off's). A CANDIDATE needs the 043 instrument's backtest.")
    w("- E0 (2022) is descriptive for the model: the width book's exits use Y22 weights trained on 2023–26.")
    w("- The 037 cache was harvested at SimpleStrategies' Parameter defaults; many columns are copies under other "
      "class prefixes (see the survivor groups).")
    w("- Multiplicity: two independent p99 confirmations over the scored columns give ≈ "
      f"{s1['expected_false_passes']} expected false passes; correlated columns make passes lumpy, not more likely.")
    w("- Costs are rough (fee + 5 bp/side); the 036 cost model is not open.")
    if s2.get("wall_seconds"):
        w(f"- Stage 2 wall time: {s2['wall_seconds'] / 3600:.1f} h.")
    OUT.write_text("\n".join(L) + "\n")
    print(f"written: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
