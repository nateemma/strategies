"""085 report: docs/BINANCE_GLOBAL.md from research/venue_global/out/{results,data,flags}.json, plus the README link.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.venue_global.report
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
OUT = HERE / "out"
DOC = STRAT / "docs" / "BINANCE_GLOBAL.md"
README = STRAT / "README.md"
LINK = ("**Binance global (backtest comparison, for readers outside the US):** [docs/BINANCE_GLOBAL.md](docs/BINANCE_GLOBAL.md) "
        "— the current books on Binance global prices and costs next to Kraken and binance.us. Backtests only.")
FEES_AS_OF = "2026-12-19"
NAMES = {"g03": "g03 (Kraken baseline)", "he2s25": "HE2 + S25",
         "mx": "HE2 + S25 + maker exits (Kraken candidate)", "mxvs": "+ volatility sizing (provisional)",
         "mxvt": "+ stronger volatility sizing (provisional)", "cs_aro": "cs_aro (binance.us reference)",
         "all3k": "all3k (top binance.us book)"}
KTRACK = ("g03", "he2s25", "mx", "mxvs", "mxvt")
VENUE = {"global": "Binance global", "kraken": "Kraken", "binance.us": "binance.us (recorded, 15m, before live US costs)"}


def _f(x, pct: bool = False) -> str:
    return "n/a" if x is None else (f"{x:+.1f}" + (" %" if pct else ""))


def _row(name: str, v: str, m: dict) -> str:
    cf = m["cash_floor"]["halves"]
    t = m["trades"]
    return (f"| {name} | {VENUE[v]} | {_f(m['early'])} | {_f(m['late'])} | {_f(cf['early']['excess_pts'])} / {_f(cf['late']['excess_pts'])} | "
            + (f"{_f(m['y2022'], True)} / {m['dd2022']:.1f} % | {'yes' if m['risk_met_both_seeds'] else 'no'} | " if m["y2022"] is not None
               else "n/a (not run) | n/a | ")
            + f"{_f(m['f15_total'], True)} | {t['trades_early']} / {t['trades_late']} / {t['trades_2022'] if t['trades_2022'] is not None else 'n/a'} / {t['trades_f15']} |")


HEAD = ("| Book | Venue | Early %/yr (2023-24) | Late %/yr (2025-26) | Excess over cash, early / late (pts) | 2022 / drawdown | "
        "2022 risk goals met | f15 (90 days) | Trades early / late / 2022 / f15 |\n|---|---|---|---|---|---|---|---|---|")


def main() -> int:
    res = json.loads((OUT / "results.json").read_text())
    data = json.loads((OUT / "data.json").read_text())
    flags = json.loads((OUT / "flags.json").read_text())
    s = res["summary"]
    commit = subprocess.run(["git", "-C", str(STRAT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    L = ["# Binance global: backtest comparison", "",
         "> **Please read first.**",
         "> - These are **backtest results**, not live or paper trading.",
         "> - The author is in the US and **cannot trade Binance global**, so there will be no live results on it.",
         "> - Past results do not predict future ones. Nothing here is advice to trade on any venue.",
         "> - The models were trained on **Kraken** prices (Kraken-track books) or **binance.us** prices (binance.us-track books), "
         "not on Binance global's. Thresholds and width cuts are the books' own; only the market-state switches "
         "(crash flags, BTC 200-day bear days) are recomputed on Binance global prices.", "",
         f"**Tested through:** 2026-12-06 (end of f15). **Data through:** {data['data_through'][:10]}. "
         f"**Run:** {dt.date.today().isoformat()} (commit `{commit}`). Seeds 1 and 2 (seed means shown), 1-minute detail on Binance global.", "",
         "**Goals** (see the [research log](RESEARCH_LOG.md)): beat cash (3-month T-bill) by at least 3 points a year in each half; "
         "in the 2022 stress year lose no more than 15 % with a drawdown of at most 25 %.", "",
         "## Kraken track", "",
         "The Kraken books on Binance global and on Kraken. HE2 + S25 holds crash entries through the crash, enters with "
         "maker orders, and trades quarter stakes while BTC is below its 200-day average. The next rows add, one after the other, maker exits "
         "(study 086), stakes of 0.5 to 1.5 times normal by the entry's volatility (096), and 0 to 2 times instead (104). "
         "These steps were chosen on Kraken over the same periods, so this is not a blind test of them; the two volatility "
         "versions are provisional until new data confirms them.", "", HEAD]
    for b in KTRACK:
        for v in ("global", "kraken"):
            L.append(_row(NAMES[b], v, s[b][v]))
    L += ["", "Reading the newer rows (figures of 2026-12-26):", "",
          "- **Maker exits do not help on Binance global.** They exist to save Kraken's higher taker fee; here they save only the "
          "spread and give up some of the bounce. Late half: 12.1 without, 7.3 with, mostly from the October 2025 crash fold.",
          "- **The late half depends on that one crash fold** (fold f11, 17 September to 16 December 2025). Without it, the late half "
          "is 4.1 (HE2 + S25), 2.8 (maker exits), 6.2 (volatility sizing) and 8.5 %/yr (stronger sizing).",
          "- **Volatility sizing was not run without maker exits**, so that combination is untested here."]
    L += ["", "## binance.us track", "",
          "The two binance.us books on Binance global and on binance.us (their recorded runs: 15-minute detail, the backtest's "
          "0.10 % per side, no spread, so before live US costs). These books were not run on Kraken for this comparison "
          "(cs_aro on Kraken is study 073's g02; see the research log). all3k has no recorded 2022 run on binance.us.", "", HEAD]
    for b in ("cs_aro", "all3k"):
        for v in ("global", "binance.us"):
            L.append(_row(NAMES[b], v, s[b][v]))
    L += ["", "## How much is cost? (Kraken track)", "",
          "The same trades priced at each venue's costs. **Price part** = Kraken's trades vs Binance global's trades, both at "
          "Binance global costs (different prices, fills and stops). **Cost part** = Kraken's trades at Kraken costs vs at "
          "Binance global costs. They add up to the gap (Kraken minus Binance global).", "",
          "| Book | Period | Kraken | Binance global | Gap | Price part | Cost part |", "|---|---|---|---|---|---|---|"]
    lab = {"early": "early %/yr", "late": "late %/yr", "y2022": "2022 %", "f15_total": "f15 %"}
    for b in KTRACK:
        for k, w in s[b]["cost_swap"].items():
            L.append(f"| {NAMES[b]} | {lab[k]} | {_f(w['kraken_at_kraken_costs'])} | {_f(w['global_at_global_costs'])} | "
                     f"{_f(w['gap'])} | {_f(w['price_part'])} | {_f(w['cost_part'])} |")
    L += ["", "## Costs on Binance global", "",
          "| Book | Gross early / late %/yr (before costs) | Net base fees | With BNB fee discount | With 3 bp spread |", "|---|---|---|---|---|"]
    for b in (*KTRACK, "cs_aro", "all3k"):
        g = s[b]["global"]
        L.append(f"| {NAMES[b]} | {_f(g['gross']['early'])} / {_f(g['gross']['late'])} | {_f(g['early'])} / {_f(g['late'])} | "
                 f"{_f(g['bnb']['early'])} / {_f(g['bnb']['late'])} | {_f(g['spread3']['early'])} / {_f(g['spread3']['late'])} |")
    L += ["", "## Method and data", "",
          f"- **Prices:** Binance's public historical data archive (spot klines, 15-minute and 1-minute), {data['source_files_verified']} "
          "files, each checked against the checksum Binance publishes; list in `research/venue_global/manifest.json`. "
          "Missing intervals are filled at the previous close with zero volume.",
          f"- **Costs:** Binance spot fees as published on {FEES_AS_OF}: base tier 0.10 % maker and taker (0.075 % with the BNB "
          "discount, shown above); 1 basis point spread on taker trades (3 bp shown above); maker entries that fill inside their "
          "15-minute bar and maker exits that fill pay no spread. Kraken: its fee tiers by the book's 30-day volume plus 2 bp. binance.us: as recorded.",
          "- **Returns:** a fixed 10,000 USD wallet; %/yr in the halves, totals for 2022 (four quarters, each on a fresh wallet; "
          "drawdown chained on one wallet) and f15 (2026-09-07 to 2026-12-06). Excess over cash uses the 3-month T-bill rate of the same days.",
          "- **Liquidity:** the books keep their volume limits. Binance global trades far more than binance.us, so those limits "
          "rarely bind; all3k (stake up to 3,000 USD when the candle allows) trades near full size more often there.",
          f"- **Market-state switches on Binance prices:** {flags['flagged_bars']} crash-flagged bars "
          f"(overlap with Kraken's flags {flags['flag_overlap_with_kraken_A1']:.0%}); BTC below its 200-day average on "
          + ", ".join(f"{k} {v:.0%}" for k, v in flags["sma200_bear_share"].items()) + " of days.",
          "- **Checks before any result was read:** every run's log shows the Binance global config, data directory and the source "
          "book's own model (same model key; no retraining); every fold traded; most matched trades opened at a different price than "
          "on the source venue (so the Binance prices were really used); HE2 + S25 held every crash entry and logged its quarter stakes; "
          "every maker exit is accounted for in the exit log; every volatility multiplier was recomputed from the Binance global bars. "
          "One check was fixed during the first run: two books load their models through a link to an older folder, and the log "
          "check now accepts the linked path (same file).",
          "- **Volatility sizing:** the multiplier ranks an entry's volatility on Binance global against the volatility of the "
          "book's earlier entries on **Kraken** (the frozen lists of studies 096 and 104). They were not rebuilt on Binance global.",
          "- **Re-run:** `zsh research/venue_global/run_global.sh` (downloads new archive files, verifies, re-runs, rewrites this page).", "",
          "### Data coverage", "", "| Pair | First bar | Last bar | Filled 15m bars | 1m rebuilds 15m |", "|---|---|---|---|---|"]
    for p, d in data["pairs"].items():
        L.append(f"| {p} | {d['first'][:10]} | {d['last'][:10]} | {d['filled_15m_share']:.2%} | {d['rebuild_15m_match']:.2%} |")
    L += ["", "Per-seed figures: `research/venue_global/out/results.json`. Earlier versions of this page: its git history.", ""]
    DOC.write_text("\n".join(L))
    r = README.read_text()
    if "docs/BINANCE_GLOBAL.md" not in r:
        anchor = "Every study's verdict is in the [research log](docs/RESEARCH_LOG.md)."
        assert r.count(anchor) == 1
        README.write_text(r.replace(anchor, anchor + "\n\n" + LINK, 1))
    print("report written", DOC.relative_to(STRAT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
