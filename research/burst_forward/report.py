"""048: report.md from instrument.json and reading.json."""
from __future__ import annotations

import json
import sys

from research.burst_forward import common as C


def main() -> int:
    if not C.READING.exists():
        print("REFUSED: run research.burst_forward.analyze first")
        return 2
    pr, ins, r = (json.loads(p.read_text()) for p in (C.PREREG, C.INSTRUMENT, C.READING))
    L = ["# 048 blind forward check of the 046 burst sizer — report\n",
         f"Window {pr['window']}, fold f14 frozen, base 150 / wallet 2500. Rule: `preregistration.json` "
         f"(commit `{r.get('rule_commit', '')[:8]}`), committed before any forward arm ran.\n",
         f"**Power first**: {pr['power']}\n", f"## Reading: **{r['reading']}**\n"]
    if r["reading"] != "INSTRUMENT_FAILED":
        L += [f"- pp: width {r['pp']['width']:+.2f}, sizer {r['pp']['sizer']:+.2f}, placebo {r['pp']['placebo']:+.2f} "
              f"(trades {r['trades']['width']} / {r['trades']['sizer']} / {r['trades']['placebo']})",
              f"- sizer − width {r['diff_pp']:+.2f} pp; paired {r['diff_usdt']:+.2f} USDT, 90% CI {r['ci90_usdt']}; "
              f"placebo − width {r['placebo_diff_pp']:+.2f} pp",
              f"- burst trades {r['n_burst']} (share {r['burst_share']}); realised multiplier burst "
              f"{r['realised_mult']['burst']} / calm {r['realised_mult']['calm']}; capital ratio {r['capital_ratio']}"
              f"{' (WARNING: outside ±15%)' if r['capital_warning'] else ''}; blocked share {r['blocked_share']}; "
              f"force-closed at end {r['open_at_end']}\n",
              "## Mechanism (width book's forward trades, mean profit ratio, bp)\n",
              "| costs | burst n | burst bp (90% CI) | calm n | calm bp (90% CI) | diff (90% CI) |", "|---|---|---|---|---|---|"]
        for k, m in r["mechanism_width_trades"].items():
            L.append(f"| {k} | {m['burst']['n']} | {m['burst']['bp']} {m['burst']['ci90']} | {m['calm']['n']} | "
                     f"{m['calm']['bp']} {m['calm']['ci90']} | {m.get('diff_bp')} {m.get('diff_ci90')} |")
        L.append("\nIn-sample (046): burst vs calm 213 vs 111 bp early, 120 vs −11 late, 98 vs −79 in 2022.\n")
    L.append("## Instrument\n")
    for k, v in ins.items():
        if isinstance(v, dict):
            L.append(f"- **{k}**: {'OK' if v.get('ok') else 'FAILED'} — `{json.dumps({a: b for a, b in v.items() if a != 'ok'}, default=str)[:300]}`")
    L += ["\n## Caveats\n", "- " + pr["no_adoption"],
          "- Costs: backtest fee + liquidity cap; 15 bp/side in the mechanism table. Bursts are likely high-slippage moments.",
          "- One window; the width book's P&L on 09-07..11-05 was seen in earlier forward checks (not the burst split)."]
    C.REPORT.write_text("\n".join(L) + "\n")
    print(f"written: {C.REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
