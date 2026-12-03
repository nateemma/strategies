"""076: report.md from screen.json and truncation.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.option_flow.report
"""
from __future__ import annotations

import json
import sys

from research.option_flow import common as C


def _f(x):
    return "—" if x is None or x != x else f"{x:+.2f}"


def main() -> int:
    s = json.loads((C.RESULTS / "screen.json").read_text())
    t = json.loads((C.RESULTS / "truncation.json").read_text())
    i = s["instrument"]
    L = ["# 076 option-flow screen: report", "", f"**Verdict: {s['verdict']}** {s.get('passes', [])}", "",
         f"- Trades: A {s['n']['A']} (net {s['book_net']['A']:+.0f} USDT), B {s['n']['B']} (net {s['book_net']['B']:+.0f}).",
         f"- Truncation: {'PASS' if t['pass'] else 'FAIL'} on {len(t['cuts'])} cuts. Controls: ctl_fwd {i['ctl_fwd']['pass']}, "
         f"ctl_random {i['ctl_random']['pass']} (needs True / False).", ""]
    if "rows" in s:
        L += ["Gains are USDT per trade, kept minus all, per window.", "",
              "| feature | gate kept A/B | gate gain A/B | p95 A/B | gate PASS | opposite sign gain A/B | split side | split gain A/B | p99 B | split PASS | B25 cut net | ρ dvol_z90 | ρ BTC atr | coverage A/B |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for f, r in s["rows"].items():
            g, o, sp = r["gate"], r["gate_opposite_descriptive"], r["split"]
            L.append(f"| {f} | {g['kept_share']['A']:.2f}/{g['kept_share']['B']:.2f} | {_f(g['gain']['A'])}/{_f(g['gain']['B'])} | "
                     f"{_f(g['p95']['A'])}/{_f(g['p95']['B'])} | {'yes' if g['pass'] else 'no'}{' EXCL' if g['excluded'] else ''} | "
                     f"{_f(o['gain']['A'])}/{_f(o['gain']['B'])} | {sp['side']} | {_f(sp['gain_A'])}/{_f(sp['gain_B'])} | "
                     f"{_f(sp['p99_B'])} | {'yes' if sp['pass'] else 'no'} | {r['b25_cut_net']:+.0f} | {r['spearman_dvol_z90']:+.2f} | "
                     f"{r['spearman_btc_atr']:+.2f} | {g['coverage']['A']:.2f}/{g['coverage']['B']:.2f} |")
    (C.HERE / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
