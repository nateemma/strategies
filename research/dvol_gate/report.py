"""075: report.md from coverage.json, truncation.json and screen.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.dvol_gate.report
"""
from __future__ import annotations

import json
import sys

from research.dvol_gate import common as C


def _f(x, d=2):
    return "—" if x is None or x != x else f"{x:+.{d}f}"


def main() -> int:
    cov = json.loads((C.RESULTS / "coverage.json").read_text())
    tru = json.loads((C.RESULTS / "truncation.json").read_text())
    s = json.loads((C.RESULTS / "screen.json").read_text())
    L = ["# 075 DVOL regime gate: report", "", f"**Verdict: {s['verdict']}** {s.get('candidates', [])}", "",
         f"- Trades: {s['n_trades']} (045 width book, as 051). B25: {s['b25_trades']} trades, book net "
         f"{s['b25_book_net_usdt']:+.0f} USDT.",
         f"- Truncation test: {'PASS' if tru['pass'] else 'FAIL'} on {len(tru['cuts'])} cuts.",
         f"- Instrument: ctl_fwd pass {s['instrument']['ctl_fwd']['pass']}, ctl_random pass "
         f"{s['instrument']['ctl_random']['pass']} (needs True / False).", ""]
    if "rows" in s:
        L += [f"CANDIDATE bar on the E0 gain: {s['bar_e0_gain']:+.2f} USDT/trade. Gains are USDT per trade, kept minus "
              "all, per era.", "",
              "| gate | kept E0/early/late | gain E0 | gain early | gain late | p95 E0/early/late | PASS | 2022 avoided | "
              "2023–26 forgone | B25 forgone | opposite sign E0/early/late | candidate |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for g, r in s["rows"].items():
            ks = "/".join("—" if r["kept_share"][e] is None else f"{r['kept_share'][e]:.2f}" for e in C.ERAS)
            p = "/".join(_f(r["null_p95"][e]) for e in C.ERAS)
            fl = (" EXCL" if r["excluded"] else "") + (" FA" if r["false_alarm"] else "") + \
                 (" SE" if r["months_2022"]["single_episode"] else "")
            o = r.get("opposite_sign_descriptive")
            os_ = "/".join(_f(o["gain"][e]) for e in C.ERAS) if o else "—"
            L.append(f"| {g} | {ks} | {_f(r['gain']['E0'])} | {_f(r['gain']['early'])} | {_f(r['gain']['late'])} | {p} | "
                     f"{'yes' if r['pass'] else 'no'}{fl} | {r['e0_loss_avoided_usdt']:+.0f} | "
                     f"{r['gain_forgone_2023_26_usdt']:+.0f} | {r['b25_forgone_usdt']:+.0f} | {os_} | "
                     f"{'**yes**' if r.get('candidate') else 'no'} |")
        L += ["", "Flags: EXCL coverage < 95%; FA B25 false alarm; SE single 2022 episode. Opposite sign is descriptive only.",
              "", "## Redundancy (Spearman at the trades' signal bars)", "",
              "| gate column | BTC atr_pct_roll | BTC drawdown ratio | rv30 | E0 gain by BTC-atr tercile (passes) |",
              "|---|---|---|---|---|"]
        for g, r in s["rows"].items():
            if "redundancy" in r:
                d = r["redundancy"]
                L.append(f"| {g} | {d['spearman_btc_atr']:+.3f} | {d['spearman_btc_dd']:+.3f} | {d['spearman_rv30']:+.3f} | "
                         f"{d.get('e0_gain_by_btc_atr_tercile', '—')} |")
        L += ["", "## Sizer view (047 stage-1: z90 > 0 split, side chosen on early)", "",
              "| variable | side | gain E0 | gain late | p99 raw E0/late | strat gain E0/late | p99 strat E0/late | PASS |",
              "|---|---|---|---|---|---|---|---|"]
        for c, r in s["sizer"].items():
            L.append(f"| {c} | {r['kept_side']} | {_f(r['gain']['E0'])} | {_f(r['gain']['late'])} | "
                     f"{_f(r['p99_raw']['E0'])}/{_f(r['p99_raw']['late'])} | {_f(r['sgain']['E0'])}/{_f(r['sgain']['late'])} | "
                     f"{_f(r['p99_strat']['E0'])}/{_f(r['p99_strat']['late'])} | {'yes' if r['pass'] else 'no'} |")
    L += ["", "## Coverage of the trades' signal bars", "", "| column | first | E0 | early | late |", "|---|---|---|---|---|"]
    for c, v in cov.items():
        if not c.endswith(("_z90", "_r365")):
            tc = v["trade_coverage"]
            L.append(f"| {c} | {v['first'][:10]} | {tc['E0']:.3f} | {tc['early']:.3f} | {tc['late']:.3f} |")
    (C.HERE / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
