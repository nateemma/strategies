"""047 T022: report.md from events / instrument / stage0-2 / verdict."""
from __future__ import annotations

import json
import sys

from research.crossing_voi import common as C
from research.crossing_voi import grammar as G
from research.indicator_voi import common as VC

OUT = C.HERE / "report.md"


def _f(x, fmt="+.2f"):
    return "–" if x is None else format(x, fmt)


def map045(sid: str) -> str:
    s45 = json.loads((VC.RESULTS / "stage1.json").read_text())["columns"]
    _, _, a, b, _ = G.BY_ID[sid]
    out = []
    for x in (a, b):
        if isinstance(x, str) and x in s45:
            r = s45[x]
            out.append(f"`{x}` {'pass' if r.get('pass') else 'fail' if 'excluded' not in r else r['excluded']}"
                       f" ρ {_f(r.get('spearman_fwd'), '+.2f')}")
    return "; ".join(out) or "–"


def main() -> int:
    if not C.VERDICT.exists():
        print("REFUSED: run verdict first")
        return 2
    ev, ins, s1, s0, s2, v = (C.read(p) for p in (C.EVENTS_META, C.INSTRUMENT, C.STAGE1, C.STAGE0, C.STAGE2, C.VERDICT))
    L = []
    w = L.append
    w("# 047 Crossing-event value-of-information screen on the gbb width book — report\n")
    w(f"Spec `specs/047-crossing-event-voi/`. Rule `preregistration.json` (commit `{v.get('rule_commit', '')[:8]}`), "
      "committed before stage 1 read any P&L. **A screen**: offline, nothing adopted.\n")
    w(f"## SUMMARY\n\n**Verdict: {v['verdict']}**" + (f" — {', '.join(c['event'] + ' (' + c['label'] + ')' for c in v['candidates'])}"
                                                    if v["candidates"] else "") + "\n")
    rows0 = s0.get("rows", {})
    if rows0:
        best = sorted(((k, r["ba_trade"].get("late")) for k, r in rows0.items() if r.get("ba_trade", {}).get("late") is not None
                       and not k.startswith("ctl_")), key=lambda x: -x[1])[:5]
        w("- **Which crossings are predictable** (mechanical forecaster, late-era BA on the book's trades): "
          + ", ".join(f"`{k}` {b:.3f}" for k, b in best) + ".")
    w(f"- **Which are worth knowing beyond the trade's own return**: {s1.get('n_survivors', 0)} of {s1.get('n_eligible', 0)} "
      f"eligible rows pass stage 1 (raw and decile-stratified gain > p99 in late and E0); {s1.get('n_pass_raw', 0)} pass on raw "
      f"gain alone. Expected by chance: {s1.get('chance', {}).get('expected_passes')} (random-control rate "
      f"{s1.get('chance', {}).get('rate')}).")
    if s2.get("rows"):
        kept = [k for k, r in s2["rows"].items() if r.get("label") and not r.get("reference")]
        w(f"- **Does a causal forecast keep the value**: {len(kept)} of {s2.get('n_survivors')} survivors "
          f"({', '.join(f'`{k}` {s2['rows'][k]['label']}' for k in kept) or 'none'}).")
    w("- **Why the lists differ**: see the tables — a predictable crossing is mostly present-state geometry; "
      "its P&L value, where any, has to survive stratification by the trade's own return.\n")
    w("## Instrument\n")
    for k, x in ins.items():
        if isinstance(x, dict):
            w(f"- **{k}**: {'OK' if x.get('ok') else 'FAILED'} — `{json.dumps({a: b for a, b in x.items() if a not in ('ok',) and not isinstance(b, dict)}, default=str)[:300]}`")
    pos = s1.get("controls", {}).get("positive", {})
    for h, r in pos.items():
        h = h.replace("ctl_fwd_16", "ctl_fwd (h=16, the amended control)")
        w(f"  - positive control h={h}: raw gain late {_f(r['gain']['late'])} (p99 {_f(r['p99_raw']['late'])}), "
          f"E0 {_f(r['gain']['E0'])} (p99 {_f(r['p99_raw']['E0'])}); stratified late {_f(r['sgain']['late'])}, E0 {_f(r['sgain']['E0'])}")
    w(f"\nEvents: {ev.get('n_event_rows')} rows, {ev.get('n_eligible')} eligible; excluded {ev.get('reasons')}; aliases "
      f"{ev.get('aliases')}; alias candidates (Jaccard) {ev.get('alias_candidates')}.\n")
    w("## Stage 1 — top 20 by the pre-registered statistic\n")
    w("| event | side | early | late (p99) | E0 (p99) | strat late (p99) | strat E0 (p99) | pass |")
    w("|---|---|---|---|---|---|---|---|")
    for k in s1.get("top20", []):
        r = s1["rows"][k]
        w(f"| `{k}` | {r['kept_side']} | {_f(r['gain']['early'])} | {_f(r['gain']['late'])} ({_f(r['p99_raw']['late'])}) | "
          f"{_f(r['gain']['E0'])} ({_f(r['p99_raw']['E0'])}) | {_f(r['sgain']['late'])} ({_f(r['p99_strat']['late'])}) | "
          f"{_f(r['sgain']['E0'])} ({_f(r['p99_strat']['E0'])}) | {'**PASS**' if r['pass'] else 'raw' if r['pass_raw'] else '–'} |")
    if s1.get("survivors"):
        w("\n### Survivors vs 045 (the series' cache columns in 045 stage 1)\n")
        w("| event | 045 | group |")
        w("|---|---|---|")
        gid = {k: i for i, g in enumerate(s1.get("groups", [])) for k in g}
        for k in s1["survivors"]:
            w(f"| `{k}` | {map045(k.split('|')[0])} | {gid.get(k)} |")
    w("\n## Stage 0 — mechanical predictability (BA on the book's trades; candidates in brackets)\n")
    for h in C.HORIZONS:
        ks = sorted((k for k in rows0 if k.endswith(f"|{h}") and not k.startswith("ctl_")),
                    key=lambda k: -(rows0[k]["ba_trade"].get("late") or 0))[:8]
        if ks:
            w(f"- h={h}: " + "; ".join(f"`{k.rsplit('|', 1)[0]}` E0 {_f(rows0[k]['ba_trade'].get('E0'), '.3f')} / "
                                        f"early {_f(rows0[k]['ba_trade'].get('early'), '.3f')} / late {_f(rows0[k]['ba_trade'].get('late'), '.3f')} "
                                        f"[{_f(rows0[k]['ba_cand'].get('late'), '.3f')}]" for k in ks))
    if s2.get("rows"):
        w("\n## Stage 2 — forecast split and break-even\n")
        w("| event | forecaster | BA late | gain E0 / early / late | p95 E0 / early / late | pass | break-even BA |")
        w("|---|---|---|---|---|---|---|")
        for k, r in s2["rows"].items():
            for n, x in r["forecasters"].items():
                w(f"| `{k}`{' (ref)' if r.get('reference') else ''} | {n} | {_f(x['ba'].get('late'), '.3f')} | "
                  + " / ".join(_f(x["gain"][e]) for e in C.ERAS) + " | " + " / ".join(_f(x["null_p95"][e]) for e in C.ERAS)
                  + f" | {'**PASS**' if x['pass'] else '–'} | {_f(r['breakeven']['breakeven_ba'], '.3f')} |")
    w("\n## Caveats\n")
    w("- A screen: offline splits ignore re-sequencing (046 found clustered-burst wallet-ceiling effects in the real book).")
    w("- E0 is descriptive for the model (Y22 exits trained on later data).")
    w("- net5 = recorded profit − 5 bp/side; 15 bp figures are in stage1.json (gain15). The 036 cost model is not open.")
    w("- The late half is not blind to the width book (045 / 046 read it); the crossing events themselves were never read.")
    OUT.write_text("\n".join(L) + "\n")
    print(f"written: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
