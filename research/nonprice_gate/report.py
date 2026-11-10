"""051 T009: report.md from coverage.json, truncation.json and screen.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nonprice_gate.report
"""
from __future__ import annotations

import json
import sys

from research.nonprice_gate import common as C


def _f(x, d=2):
    return "—" if x is None or x != x else f"{x:+.{d}f}"


def main() -> int:
    cov = json.loads((C.RESULTS / "coverage.json").read_text())
    tru = json.loads((C.RESULTS / "truncation.json").read_text())
    s = json.loads((C.RESULTS / "screen.json").read_text())
    L = ["# 051 non-price regime gate: report", "",
         f"**Verdict: {s['verdict']}** {s.get('candidates', [])}", "",
         f"- Trades: {s['n_trades']}. B25 (2025-10-06 to 2026-07-01, BTC −54%): {s['b25_trades']} trades, book net "
         f"{s['b25_book_net_usdt']:+.0f} USDT.",
         f"- Truncation test: {'PASS' if tru['pass'] else 'FAIL'} on {len(tru['cuts'])} cuts (every row up to each cut).",
         f"- Instrument: ctl_fwd pass {s['instrument']['ctl_fwd']['pass']}, ctl_random pass "
         f"{s['instrument']['ctl_random']['pass']} (needs True / False).", ""]
    if "rows" in s:
        L += [f"CANDIDATE bar on the E0 gain: {s['bar_e0_gain']:+.2f} USDT/trade (max of 049 baselines and the "
              "best price-only gate). Gains are USDT per trade, kept minus all, per era.", "",
              "| gate | kept E0/early/late | gain E0 | gain early | gain late | p95 E0/early/late | PASS | 2022 avoided | "
              "2023–26 forgone | B25 forgone | top 2022 month | candidate |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for g, r in s["rows"].items():
            ks = "/".join("—" if r["kept_share"][e] is None else f"{r['kept_share'][e]:.2f}" for e in C.ERAS)
            p = "/".join(_f(r["null_p95"][e]) for e in C.ERAS)
            flags = (" EXCL" if r["excluded"] else "") + (" FA" if r["false_alarm"] else "") + \
                    (" SE" if r["months_2022"]["single_episode"] else "")
            L.append(f"| {g} | {ks} | {_f(r['gain']['E0'])} | {_f(r['gain']['early'])} | {_f(r['gain']['late'])} | {p} | "
                     f"{'yes' if r['pass'] else 'no'}{flags} | {r['e0_loss_avoided_usdt']:+.0f} | "
                     f"{r['gain_forgone_2023_26_usdt']:+.0f} | {r['b25_forgone_usdt']:+.0f} | "
                     f"{r['months_2022']['top_month_share']} | {'**yes**' if r['candidate'] else 'no'} |")
        L += ["", "Flags: EXCL coverage < 95% in an era; FA B25 false alarm; SE single 2022 episode.", "",
              "## Sizer view (047 stage-1: z90 > 0 split, side chosen on early)", "",
              "| variable | side | gain E0 | gain late | p99 raw E0/late | strat gain E0/late | p99 strat E0/late | PASS |",
              "|---|---|---|---|---|---|---|---|"]
        for c, r in s["sizer"].items():
            L.append(f"| {c} | {r['kept_side']} | {_f(r['gain']['E0'])} | {_f(r['gain']['late'])} | "
                     f"{_f(r['p99_raw']['E0'])}/{_f(r['p99_raw']['late'])} | {_f(r['sgain']['E0'])}/{_f(r['sgain']['late'])} | "
                     f"{_f(r['p99_strat']['E0'])}/{_f(r['p99_strat']['late'])} | {'yes' if r['pass'] else 'no'} |")
    L += ["", "## Coverage of the trades' signal bars", "", "| column | first | E0 | early | late |", "|---|---|---|---|---|"]
    for c, v in cov.items():
        if c.endswith(("_z90", "_r365")):
            continue
        tc = v["trade_coverage"]
        L.append(f"| {c} | {(v['first'] or '—')[:10]} | {tc['E0']:.3f} | {tc['early']:.3f} | {tc['late']:.3f} |")
    (C.HERE / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:8]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
