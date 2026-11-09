# Feature Specification: Indicator value-of-information screen on the gbb width book

**Feature Branch**: `master` (nested strategies repo; no feature branch)

**Created**: 2026-11-09

**Status**: Draft

**Input**: User description: "is there a way to assess all of the indicators to see which are the most predictable (if any)?" → agreed design: an offline screen of every 037 indicator column by the value of knowing its future (24 bars ahead) for the width book's own trades, then forecastability beyond persistence for the columns that matter, then an offline check that a causal forecast keeps the value. Full brief recorded in the conversation of 2026-11-09 (follow-up to 043/044).

## Context

043 (Ichimoku Chikou leak) and 044 (band-width expansion) asked "would knowing indicator X's future pay?" one indicator at a time, at the cost of a backtest sweep each, and both said no. 044 also showed that the obvious ranking — "which indicator is most predictable" — is misleading: band width is very forecastable, yet perfect knowledge of it did not improve the width book. This feature asks the question for every indicator at once, offline, using only trades that already exist, and ranks columns by what their future would be worth before asking whether it can be forecast.

It is a SCREEN: NNNC is suspended until the 036 cost gate opens. Nothing here is adopted; a column that survives becomes a candidate for a later oracle backtest with the 043 instrument.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Rank every indicator by the value of its future (Priority: P1)

The researcher wants one table that says, for every causal 037 indicator column, whether knowing the direction of its change over the next 24 bars would separate the width book's better trades from its worse ones, consistently in all three eras (2022, early, late), judged against that column's own chance level.

**Why this priority**: It is the ceiling. If no column's future is worth knowing, no forecaster of any column can help this book, and stages 2–3 are moot.

**Independent Test**: Run stage 1 on the existing width-book trades and the 037 cache; it produces a per-column table (direction, per-era gain per trade, null percentiles, pass/fail, return-proxy diagnostic) and the instrument checks, without any other stage.

**Acceptance Scenarios**:

1. **Given** the 1583 width-book trades and the 037 cache, **When** stage 1 runs, **Then** every eligible column gets a row with its direction chosen on early and its gains in late and E0 compared with its own 99th-percentile shift null.
2. **Given** the positive control (the trade bar's own 24-bar forward return bit), **When** stage 1 runs, **Then** it passes; **and** the seeded placebo column fails. Otherwise the screen is INSTRUMENT_FAILED and no column result is read.
3. **Given** the cache's band width, **When** the 044 bit is recomputed from it, **Then** it matches the 044 census sink on at least 99% of matched candidates and reproduces 044's descriptive split.

---

### User Story 2 - Which indicators are forecastable beyond persistence (Priority: P2)

The researcher wants to know, for each column, how well its 24-bar change can be forecast from its own current state (persistence), and, for the columns that matter, whether other indicators or the new-information inputs forecast it better than persistence does.

**Why this priority**: It answers the user's literal question ("which are the most predictable") and, for the columns whose future is valuable, whether the value is reachable.

**Independent Test**: Run stage 2 on any list of columns; it produces walk-forward balanced accuracies per era for persistence and both challengers on the width book's trades.

**Acceptance Scenarios**:

1. **Given** every eligible column, **When** stage 2 runs its persistence model, **Then** a descriptive ranking by persistence balanced accuracy per era is written.
2. **Given** the stage-1 survivors plus the top 20 columns by stage-1 statistic, **When** stage 2 runs the challengers, **Then** each gets a skill-beyond-persistence value per era (challenger minus persistence balanced accuracy), with no training row whose 24-bar outcome reaches into the test window.

---

### User Story 3 - Does a causal forecast keep the value (Priority: P3)

For each stage-1 survivor, the researcher wants to know whether splitting the trades by a causal forecast of the bit (instead of the perfect bit) still improves the per-trade outcome in every era.

**Why this priority**: Only a column that passes this is worth a backtest.

**Independent Test**: Run stage 3 on the stage-1 survivors' stage-2 forecasts; it writes per-column, per-forecaster gains and a verdict.

**Acceptance Scenarios**:

1. **Given** a survivor and its three forecasts, **When** stage 3 runs, **Then** the column is a CANDIDATE only if some forecaster's kept half beats the era's book per trade in every era and exceeds that forecaster's 95th-percentile shift null in every era.
2. **Given** no survivor passes, **When** the verdict is written, **Then** it reads NO_CANDIDATE.

### Edge Cases

- A trade whose bar t or t+24 is missing in the cache, or falls on a bar that is not data_ok: the trade is unmatched for that column; a column matched on fewer than 90% of trades in any era is excluded with reason `coverage`.
- Discrete or mostly constant columns (ties at the median): the minority half under 20% of matched trades → excluded, reason `degenerate`.
- Calendar columns: their future value is known now → excluded, reason `calendar`.
- Columns that are price levels or price-scaled: their change is mostly the trade's own price move → kept, tagged, and their return-proxy diagnostic shown beside them.
- Near-duplicate columns: many 037 columns are copies under other class prefixes; they are reported, not merged, and the report groups survivors with correlation above 0.95 on the matched trades.
- Trades near the cache end (2026-09-06) whose t+24 is beyond it: unmatched.
- E0 trades come from a book whose exits use Y22 weights trained on later data: E0 is descriptive for the model, exactly as in 044.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The screen MUST use exactly the width book's trades already recorded by 044's off arm (15 walk-forward folds + four 2022 quarters, 1583 trades) and MUST run no backtest and train no NN model.
- **FR-002**: Each trade's signal bar MUST be the candle 15 minutes before its open; a column's change MUST be its value 24 bars (6 h) after the signal bar minus its value at the signal bar, on the same pair.
- **FR-003**: Eligible columns MUST be the 037 cached columns of kind value whose causality check passed; calendar columns MUST be excluded; price_level, price_scaled and non_stationary columns MUST be kept and tagged.
- **FR-004**: Each column's bit MUST be "change above the pooled median of its change over the matched trades"; the threshold MUST NOT use any P&L.
- **FR-005**: Net per trade MUST be the recorded profit (fee already charged) minus 5 bp per side of slippage on the stake (net5); a 15 bp per side figure MUST be reported beside it.
- **FR-006**: Stage 1 MUST choose the column's direction (the bit value whose trades have the higher mean net5) on the early era only, and MUST score the late and E0 eras by gain = mean net5 of the chosen-direction trades minus the era's mean net5 per trade.
- **FR-007**: Stage 1's null MUST be, per column, 1000 circular shifts of its bit within each era over trades in time order, with the direction re-chosen on early for every shift; a column passes stage 1 only if its gain exceeds its null's 99th percentile in BOTH late and E0.
- **FR-008**: Stage 1 MUST report, per column, the Spearman correlation of its change with the trade's own 24-bar forward return, and the gain recomputed within forward-return-sign strata (descriptive).
- **FR-009**: Instrument checks MUST run before any column result is read, and a failure MUST set the verdict to INSTRUMENT_FAILED: (a) the 044 bit recomputed from the cache matches the 044 census sink on at least 99% of matched candidates; (b) 044's descriptive split (per era, per bit: n and net5) is reproduced exactly from the census bit, and on the trades matched to both census and cache the cache-bit split equals the census-bit split within 2 trades and 1% net5 per half (trades on the cache's warm-up bars are reported); (c) the positive control (forward 24-bar return bit) passes stage 1; (d) the seeded placebo fails stage 1.
- **FR-010**: Stage 2 MUST fit, for every eligible column, a persistence forecaster of the bit from the column's current value and its own 24-bar change, and report its balanced accuracy per era on the matched trades (descriptive ranking).
- **FR-011**: For the stage-1 survivors plus the top 20 columns by stage-1 statistic (the lower of the two confirm eras' null percentile ranks of the observed gain, ties broken by mean gain), stage 2 MUST also fit challenger I (persistence features + the untagged 037 value columns) and challenger N (persistence features + the new-information inputs) and report skill beyond persistence per era.
- **FR-012**: All stage-2 forecasters MUST be trained walk-forward on tradeable gbb-candidate bars (data_ok, volume > 0) of the 10 pairs whose 24-bar outcome ends before the test window starts, MUST refit per test window, and any scaling MUST be fitted on the training rows only.
- **FR-013**: Stage 3 MUST, for every stage-1 survivor and each of its forecasters, split that window's trades by the forecast bit (direction from stage 1) and pass the column only if the kept half's gain over the era's book per trade is > 0 in every era AND above that forecaster's 95th-percentile shift null in every era.
- **FR-014**: The rules, thresholds, seeds, the placebo construction and the candidate list rule MUST be committed in a pre-registration before stage 1 computes any P&L statistic, and every stage MUST refuse to run if the pre-registration is missing or changed.
- **FR-015**: The verdict MUST be one of INSTRUMENT_FAILED, NO_CANDIDATE, CANDIDATES(list), and MUST name the stage at which each top column stopped.
- **FR-016**: The report MUST state that this is a screen (NNNC suspended), that offline splits ignore re-sequencing (a blocked entry would free its pair for a later candidate in a real backtest), and that E0 is descriptive for the model.
- **FR-017**: No code under Framework/ and no strategy file MAY change.

### Key Entities

- **Trade**: one width-book trade — pair, open time, era, window, net5, net15, signal bar, forward 24-bar return.
- **Column**: one 037 cached indicator column — name, tag, eligibility and reason, change per matched trade, threshold, bit.
- **Stage-1 row**: column → direction, per-era gain, null percentiles, pass, return-proxy Spearman, stratified gain.
- **Forecaster**: persistence / challenger I / challenger N — per test window predicted bit on that window's trades, per-era balanced accuracy.
- **Verdict**: overall outcome and, per examined column, the stage it stopped at.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Every 037 value column is either scored in the stage-1 table (pass/fail) or listed as excluded with a reason; zero columns silently missing.
- **SC-002**: All four instrument checks are recorded with their measured values; the positive control's gains exceed its null 99th percentile in both confirm eras.
- **SC-003**: The persistence ranking covers every eligible column in all three eras.
- **SC-004**: The verdict is reproducible: re-running every stage from the committed inputs yields byte-identical result files.
- **SC-005**: The whole study (all stages) completes in under 4 hours of wall time with one heavy job at a time.
- **SC-006**: The report answers, in its first section, which columns (if any) are worth a backtest and which are the most forecastable, and why the two lists differ.

## Assumptions

- The 044 off arm's trades equal the width book's (`w_free`) trades on all 15 folds (044 instrument check) and are the reference population; no new backtest is needed.
- The 037 harvest cache (2021-01-01 → 2026-09-06, 15m, 11 pairs incl. BTC) is the indicator source; it was built at SimpleStrategies' Parameter defaults (037 pitfall) — accepted, since the question is about indicator values, not their strategies' tuned signals.
- Raw buy/sell signal columns are out of scope (binary; their "future" is a different question).
- Horizon is 24 bars only (as in 044); other horizons are out of scope.
- Early = folds f00–f07, late = f08–f14, E0 = the four 2022 quarters (044's eras).
- The new-information inputs are the 037 cache's `ni:*` columns (035 market-structure, order-flow and positioning inputs); funding/depth beyond them are out of scope.
- A CANDIDATE is only a recommendation for a later 043-instrument oracle backtest; that backtest is out of scope.
