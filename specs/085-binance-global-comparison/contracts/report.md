# Contract: report page `docs/BINANCE_GLOBAL.md` (085)

Plain GitHub markdown. No images, no HTML that GitHub strips, no local paths, no personal details.

1. **Title**: "Binance global: backtest comparison".
2. **Caveats box** (first screen, a blockquote):
   - backtest results only, not live or paper trading;
   - the author is in the US and cannot trade Binance global, so no live results will exist;
   - past results do not predict future ones, and none of this is advice;
   - models were trained on Kraken (Kraken-track books) or binance.us (binance.us-track books) prices, not Binance global's.
3. **Data and run line**: data end date, run date, commit, periods (early 2023-24, late 2025-26, 2022, f15), seeds 1 and 2, 1-minute detail.
4. **Goals line**: the project's goals in one sentence each (cash floor +3 points in each half; 2022 ≥ −15 % with drawdown ≤ 25 %), linking to `docs/RESEARCH_LOG.md`.
5. **Table: Kraken track**. Rows: g03 and HE2 + S25 × {Binance global, Kraken}. Columns: early %/yr, late %/yr, excess over cash early / late, 2022 % / drawdown, RISK met, f15 90-day %, cost share (gross − net, as a share of gross), trades (early / late / 2022 / f15), basis (simulation level, wallet). Seed means; per-seed values in a details block.
6. **Table: binance.us track**. Rows: cs_aro and all3k × {Binance global, binance.us (recorded, 15m, before live US costs)}. Same columns, with "n/a" where a venue figure was never run, and a note saying why.
7. **Table: cost swap** (Kraken track): Kraken trades at Kraken costs, at global costs; global trades at global costs, at Kraken costs. Then the gap split into a price part and a cost part.
8. **Sensitivity**: Binance global net at the BNB discount and at a 3 bp spread.
9. **Method and data**: tested through / data through dates; Binance fees as published on <date> (base 0.10 %, BNB 0.075 %); a per-pair coverage table (first and last bar, filled-bar share, 1m/15m rebuild match); the source (Binance's public archive, checksum-verified; file count; manifest path); gap filling; the 1m/15m rebuild match; what was kept fixed (models, thresholds, width cuts) and what was recomputed (crash flags, 200-day bear days); the liquidity note; how to re-run (one command).
10. **History**: a link to the git history of this page.
