# Feature Specification: Binance Global Venue Comparison

**Feature Branch**: none (commits go to master; spec-kit does not create branches here)
**Feature Directory**: `specs/085-binance-global-comparison`
**Created**: 2026-12-19
**Status**: Draft
**Input**: User description: "Binance global venue comparison: a public, re-runnable backtest comparison of the project's strategies on Binance global (spot) prices and costs, next to binance.us and Kraken, with a report readable on GitHub and linked from the main README." Requested by the user on 2026-12-18. People in other countries often ask about Binance global. A deep, low-cost venue also shows how much of a book's result goes to trading costs: Kraken fees took about 27 of g03's 30 lost points in 2022.

Numbering: research studies and specs share one sequence in `docs/RESEARCH_LOG.md`, so this feature takes 085, the next free number. Spec-kit's own scan would have picked 078, which clashes with study 078.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - A reader outside the US sees how the strategies would have done on Binance global (Priority: P1)

A reader finds the project on GitHub and wants to know whether the strategies would work on Binance global, the venue they can use. From the main README they open one report page. It shows each book's backtest results on Binance global prices and costs next to the same book on binance.us and Kraken. The page states plainly that these are backtests, not live results, and that the author cannot trade Binance global.

**Why this priority**: This is the reason for the feature: it answers the question readers ask most often, on the public page.

**Independent Test**: Open the README on GitHub, follow the link, and check that the report shows every listed book on Binance global and on every venue where the project has recorded a result for it ("n/a" with a reason elsewhere), with the caveats, the data end date and the run date visible without scrolling past the first table.

**Acceptance Scenarios**:

1. **Given** the README on GitHub, **When** a reader follows the Binance global link, **Then** the report page opens and renders (tables, no broken formatting) without any local tools.
2. **Given** the report page, **When** a reader looks at the first screen, **Then** they see the caveats (backtest only; author cannot trade Binance global from the US; past results do not predict future ones; models trained on another venue's prices unless stated), the data end date and the run date.
3. **Given** the report page, **When** a reader looks up a book, **Then** they find, for each venue: %/yr in the early half (2023-24) and the late half (2025-26), the 2022 loss and its drawdown, the excess over cash in each half, and the share of gross return taken by costs.

---

### User Story 2 - The author sees how much of each book's result is cost (Priority: P1)

The author wants to know, for each book, how much of the gap between venues is trading cost and how much is price behaviour. That shows whether a cheaper, deeper venue would change a decision such as "the Kraken book misses the cash floor".

**Why this priority**: It turns the comparison into a research result. It separates cost effects from venue price effects, which feeds the Kraken work (2022 risk, late-half cash floor).

**Independent Test**: For one book, the report shows the same trades priced under each venue's costs ("cost swap") next to the venue's own run, so the cost and price parts of the gap add up to the total gap.

**Acceptance Scenarios**:

1. **Given** a book run on Binance global prices, **When** its trades are re-priced at Kraken costs and at binance.us costs, **Then** the report shows the result under each cost schedule, so the cost part of the venue gap is visible.
2. **Given** the report, **When** the author compares venues for one book, **Then** the gross (before costs) and net results are both shown.

---

### User Story 3 - The comparison is re-run when new data arrives (Priority: P2)

Every few months the author re-runs the comparison with newer data, for example after the f16 window. One command fetches or verifies the data, runs the books and rewrites the report. The report records the new data end date and run date and keeps the earlier results traceable in git history.

**Why this priority**: The user asked for a comparison to run occasionally. Without a single command it would go stale.

**Independent Test**: Run the single command with the data already present. It finishes without manual steps, and the regenerated report differs only in the run date when nothing else changed.

**Acceptance Scenarios**:

1. **Given** new monthly data published by the source, **When** the author runs the re-run command, **Then** new data is downloaded, verified against its published checksums and added to the manifest, and the report shows the new data end date.
2. **Given** a verification failure (checksum mismatch, gap, overlap mismatch with existing data), **When** the command runs, **Then** it stops before any backtest and says which file failed.
3. **Given** no new data, **When** the command runs, **Then** the results are identical to the previous run (deterministic).

---

### Edge Cases

- **A pair is missing for part of the period on Binance global** (for example, listed later): the report shows the coverage per pair, and the book runs on the pairs and dates available, with that disclosed.
- **Binance global data has zero-volume or missing bars**: these are filled and flagged the same way as the existing venue data, and the share of filled bars per pair is reported.
- **A model trained on one venue's prices is run on another venue's prices**: the report states which venue each model was trained on.
- **Fee schedules change over time**: the fee schedule used is dated and stated. The report does not claim to model historical fee changes unless it does so.
- **f15 or later data is not yet published**: the report covers what exists and states the data end date. It never extrapolates.
- **Results that would look like advice**: the report gives figures and caveats only. It does not recommend trading on any venue.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The feature MUST build Binance global spot candles at 15-minute and 1-minute resolution for the 10 traded pairs (ZEC, XRP, SOL, LINK, NEAR, AAVE, AVAX, LTC, BCH, DOT) plus BTC and ETH, from 2021-01 to the latest published month (at least through 2026-12-06 for f15). The source is Binance's public historical data archive.
- **FR-002**: Every downloaded file MUST be verified against the checksum the source publishes and recorded in a manifest (URL, fetch time, size, checksum). Files already on disk (15-minute, 2021-01 to 2026-09-07, from study 035) MUST be verified the same way or re-downloaded.
- **FR-003**: The 1-minute candles MUST rebuild the 15-minute candles (traded minutes only) on at least 99 % of bars for every pair, or the data is refused.
- **FR-004**: The feature MUST run these books on Binance global prices with Binance global costs, over the walk-forward folds f00-f14 (early half 2023-24, late half 2025-26), the 2022 stress year, and f15, seeds 1 and 2, at 1-minute detail:
  - **Kraken track**: g03 (baseline) and the Kraken candidate HE2 + S25 (crash hold + maker entries + quarter stakes when BTC is below its 200-day average).
  - **binance.us track**: cs_aro (reference) and all3k (top binance.us book).
- **FR-005**: Binance global costs MUST use Binance's published spot fee schedule at the base tier (dated in the report), plus a stated spread assumption on taker legs. A sensitivity line MUST show the result at the BNB-discounted fee and at a wider spread.
- **FR-006**: The comparison MUST show each book on its other venues (binance.us, Kraken) using the results already recorded by the project, and MUST say when a venue's figures come from a different simulation level (for example 15-minute instead of 1-minute).
- **FR-007**: For every book and venue the report MUST show: %/yr early and late, 2022 total and chained drawdown, f15 total, excess over cash per half (the project's cash floor, 077), the 2022 risk goals met or not, gross vs net (cost share), the number of trades, and the basis of the figures (simulation level and wallet basis).
- **FR-008**: The report MUST include a cost swap for each Kraken-track book: the Binance global trades re-priced at Kraken costs and the Kraken trades re-priced at Binance global costs, so the cost part and the price part of the venue gap are shown separately.
- **FR-009**: The report MUST be a markdown page in `docs/` that renders on GitHub, linked from the main README with a one-line description.
- **FR-010**: The report MUST state on its first screen: these are backtest results, not live or paper trading; the author is in the US and cannot trade Binance global; past results do not predict future ones; which venue's prices each model was trained on; the data end date; the run date.
- **FR-011**: One command MUST re-run the whole comparison (data check or refresh, backtests, report) without manual steps, and MUST stop before any backtest if data verification fails. The tested periods are a fixed list (2023-26 walk-forward, 2022, f15). A new fold (for example f16) joins the list once its models and plans exist. The report shows both "tested through" (the last tested day) and "data through" (the last downloaded day).
- **FR-012**: The runs MUST NOT touch the running dry-run bots or data recorders, MUST run backtests on CPU beside any GPU job, and MUST follow the project's one-trainer-at-a-time rule if any training is added later.
- **FR-013**: Nothing in the feature may use API keys, accounts or order placement on any venue.
- **FR-014**: The report and committed files MUST contain no personal details and no local paths (the repository is public).
- **FR-015**: Each run MUST be recorded in the research log (`docs/RESEARCH_LOG.md`) with its date, data end and headline result, and the report's previous versions MUST stay in git history.

### Key Entities *(include if feature involves data)*

- **Venue**: binance.us, Kraken, Binance global; each has a price source, a dated fee schedule (maker / taker by tier) and a spread assumption.
- **Candle set**: one venue's 15-minute and 1-minute OHLCV per pair, with coverage dates, filled-bar share and a manifest entry per source file.
- **Book**: a strategy configuration (g03, HE2 + S25, cs_aro, all3k), its trained models (which venue's prices they were trained on), and its per-seed threshold.
- **Run**: one book × venue × period (f00-f14, 2022, f15) × seed, with its trades, gross and net result.
- **Report**: the generated comparison page, with its data end date, run date, caveats and tables.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A reader can go from the README to the comparison table in one click, and the page shows all four books on Binance global, each next to every recorded result on binance.us and Kraken (a cell without a recorded result says "n/a" and why).
- **SC-002**: 100 % of Binance global source files used are checksum-verified and listed in the manifest; the 1-minute data rebuild the 15-minute data on at least 99 % of bars for every pair.
- **SC-003**: The re-run command completes end to end on unchanged data and reproduces the previous figures exactly.
- **SC-004**: For each Kraken-track book, the cost part and the price part of the Kraken vs Binance global gap add up to the total gap within 0.1 %/yr.
- **SC-005**: All four caveats, the data end date and the run date appear on the report's first screen.
- **SC-006**: A scan of the committed report and files finds no personal details or local paths.

## Assumptions

- **Models are not retrained on Binance global prices in this feature.** The Kraken-track books use their Kraken-trained models and the binance.us books their binance.us-trained models, run on Binance global prices. This matches how the project tested Kraken first (072, "does the book transfer"). Retraining on Binance global prices is a possible later extension, needing GPU time and its own decision.
- **Fee basis**: Binance global spot base tier, 0.10 % maker and 0.10 % taker, as published on the run date. The 0.075 % BNB-discounted fee is reported as sensitivity. Tier changes by 30-day volume are ignored at these stake sizes (a 10,000 USD wallet stays in the base tier).
- **Spread**: 1 basis point per taker leg for these pairs on Binance global (deep books), with 3 bp as sensitivity. Maker entries (E2) pay no spread, as on Kraken.
- **Maker fills**: E2's in-bar maker fill rule is applied to Binance global candles the same way as on Kraken. It is not separately validated against Binance prints in this feature, and the report says so.
- **Thresholds and width cuts** are kept from each book's own runs, as in the 072 Kraken price test. The **market-state switches** (crash flags, 200-day BTC bear days) are recomputed on Binance global prices with the existing rules. Nothing is re-tuned. (Refined in research.md §5, 2026-12-19.)
- **Cash floor** uses the project's existing 3-month T-bill series (077), the same for every venue.
- **Downloads** from Binance's public archive are covered by the user's OK of 2026-12-18. No other new data source is needed.
- **The report is a static generated markdown page**, refreshed by the re-run command and committed. No web hosting beyond GitHub's own rendering.

## Addition 2026-12-26 (backlog B32): three newer Kraken books

Written before any of these runs. Descriptive only: no verdict, no book is kept, dropped or changed because of it.

- **Books:** HE2+S25 with maker exits (086, `mx`), with the volatility stake-up (096, `mxvs`, m = 0.5 + p) and with the stronger
  tilt (104, `mxvt`, m = 2p). Seeds 1 and 2; f00-f14, 2022 and f15; 18 runs. Same trained models as the Kraken runs (model keys
  must match), 1-minute detail, 086's exit order settings, 085's data and market-state switches unchanged. The four 085 books
  are not run again.
- **Volatility lists:** the frozen Kraken lists (`research/vol_sizer/pools.json`), not rebuilt on Binance global. The question is
  how the same book does at another venue, and the lists are part of the book. A Binance entry's volatility is measured on
  Binance bars. If the venues' volatility differs, the average stake differs too; the mean multiplier is reported.
- **Costs:** as 085; a maker exit that fills pays no spread (the fee is the same 0.10 % at the base tier).
- **Known before running:** on Kraken, seed means early / late %/yr: HE2+S25 13.5 / 3.4, mx 16.0 / 3.6, mxvs 20.9 / 7.5,
  mxvt 25.1 / 11.2. HE2+S25 on Binance global 32.6 / 12.1. The three steps were chosen on Kraken over these same periods, so a gain
  here is not independent evidence. Cheaper fees should shrink what maker exits add.
- **Instrument (before any P&L):** 085's checks; plus 086's exit accounting (every custom exit posted and accounted for, no fill at or
  before its post, none off its price, over 30 % filled as maker); plus, for the sized books, a logged decision for every trade,
  every multiplier equal to the one recomputed from the frozen list, volatility equal to the Binance bars' on at least 99 %,
  at least 85 % of `mx`'s entries kept, and (f00-f14) stake ratio to `mx` rank-correlated with the multiplier at 0.5 or more.

**Amendment 1 (2026-12-26, after the instrument failed, before any P&L was read).** Two checks were wrong, not the runs, and no
run is repeated. (1) The volatility check looked up the 15-minute bar at the exact entry minute; entries that open inside a bar
(1-minute detail) found none (45 of 1,208 trades in `gl_mxvt_wf_1`, every mismatch of that run). It now floors the entry time to the
bar, as the strategy does. (2) The stake check allowed 2 % + 1 cent; `mxvt` sizes some entries to a few dollars, where rounding
down to the coin step is more than that (15 trades of 1 to 15 USD, off by less than 0.40 USD). It now allows the larger of 2 %
and one coin step at the trade's price. (A first version allowed a flat 1 USD and still flagged one 2022 NEAR trade per seed:
39.58 USD at 14.253 is 2.777 coins, rounded down to 2.7, 1.10 USD less.) Two
coin steps are allowed when the maker entry did not fill and was placed again, because freqtrade then rounds twice (one 2022 BCH
trade per seed: 2.08 USD, 0.007 coins, then 0.006). The other thresholds are unchanged.
