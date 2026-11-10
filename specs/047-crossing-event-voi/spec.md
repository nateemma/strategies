# Feature Specification: Crossing-event value-of-information screen on the gbb width book

**Feature Branch**: `master` (nested strategies repo; no feature branch)

**Created**: 2026-11-10

**Status**: Draft (amended 2026-11-10 in planning, from the cache columns' value ranges and before any P&L was read: Fisher and bb_position levels follow the cache's ±1 scaling; tie rule)

**Input**: User description: "what about looking ahead for crossing-type events? For example a long- and short-term MA (EMA, SMA, ZMA etc), MACD, an oscillator, guard_metric crossing +/- 0.9 etc. Would that be predictable, or even useful?" → "spec the crossing study as 047 (to be done after 046 finishes)". Agreed design: crossing events generated from a grammar (not hand-picked), a mechanical-predictability baseline, the perfect-knowledge value on the width book's trades with the value beyond the trade's own return, then whether a causal (first of all mechanical) forecast keeps it. Follow-up to 045.

## Context

045 screened the future *levels* of 541 indicator columns 24 bars ahead. 235 had value, but almost all of it was the trade's own price move in another form. None could be forecast beyond persistence except `dymi_period`, whose "future" was its present state, a volatility burst. It did not screen crossing *events*: the sign change of fast − slow, a line against its signal, or an oscillator through a threshold.

A crossing in the next few bars is largely mechanical. It is set by the current gap, how fast the gap is closing, and the price move needed to close it, so a model will score well on it. The predictability that remains is a price-direction forecast in disguise, and 038 found none that clears costs. The question is therefore not "which crossing is most predictable" but three separate ones:
1. Would knowing a crossing in advance improve the width book's trades beyond knowing their own return?
2. Does the mechanical, present-state part of that knowledge keep the value?
3. Does anything forecast the rest?

It is a SCREEN: offline, no backtests, nothing adopted. A candidate becomes a sizer or filter lead for a later pre-registered backtest, as 045's `dymi_period` became 046. It runs after 046 finishes (one heavy job at a time).

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Rank every crossing event by the value of knowing it (Priority: P1)

The researcher wants one table that says, for every crossing event in the grammar, direction and horizon, whether knowing that it will happen within the next h bars of a trade's signal bar separates the width book's better trades from its worse ones. The split must hold in both confirm eras (late, E0), against the event's own chance level, and it must still hold once the trade's own return over the same h bars is accounted for.

**Why this priority**: It is the ceiling. If no crossing's future is worth knowing beyond the trade's own return, no forecaster of crossings can help this book, and stages 0 and 2 become descriptive.

**Independent Test**: Run stage 1 on 045's trade table and the 037 cache. It produces a per-event table (direction, per-era gain, stratified gain, null percentiles, pass/fail) and the instrument checks, without any other stage.

**Acceptance Scenarios**:

1. **Given** the 1583 width-book trades and the 037 cache, **When** stage 1 runs, **Then** every eligible event × direction × horizon gets a row with its split side chosen on early, and its raw and return-stratified gains in late and E0 compared with its own 99th-percentile shift nulls.
2. **Given** the positive control (close crosses up through the Bollinger middle band within h, the reversion target), **When** stage 1 runs, **Then** its raw gain passes at h = 4 and h = 16. **And** the negative control (a seeded random event at the control's base rate per pair) fails. Otherwise the screen is INSTRUMENT_FAILED and no event result is read.
3. **Given** an event built from cache columns that have a native difference column (for example, macd − macdsignal against macdhist), **When** it is recomputed both ways, **Then** the crossing bars agree on at least 99.9% of bars.

---

### User Story 2 - How mechanical is each crossing (Priority: P2)

The researcher wants to know, for every event and horizon, how well it can be predicted from present-state geometry alone: the current gap, its recent slope, the gap in volatility units, the move needed to close it, and the bars since the last crossing. This is a descriptive "mechanical predictability" ranking. It answers the user's literal question ("would that be predictable?") and is the baseline any real forecast must beat.

**Why this priority**: It separates predictability that comes free with the present from predictability that would need a forecast.

**Independent Test**: Run stage 0 on any list of events. It writes walk-forward balanced accuracy per era for the mechanical forecaster, on the width book's trades and on all candidate bars.

**Acceptance Scenarios**:

1. **Given** every eligible event, **When** stage 0 runs, **Then** a ranking by mechanical balanced accuracy per era and horizon is written, with the event's base rate beside it.
2. **Given** any training window, **When** a forecaster is fitted, **Then** no training row's h-bar outcome reaches into the test window.

---

### User Story 3 - Does a causal forecast keep the value (Priority: P3)

For each stage-1 survivor, the researcher wants to know whether splitting the trades by the mechanical forecast keeps the improvement in every era, and if not, whether a challenger (mechanical features plus other indicators and the new-information inputs) does. The researcher also wants to know how accurate a forecast would have to be (break-even balanced accuracy) against how accurate one is.

**Why this priority**: Only an event that passes this is worth a backtest. A pass by the mechanical forecaster means the lead is a present-state feature, needing no forecast.

**Independent Test**: Run stage 2 on the stage-1 survivors. It writes, per event and forecaster, the per-era gain of the forecast split, the break-even balanced accuracy and a verdict.

**Acceptance Scenarios**:

1. **Given** a survivor and its forecasts, **When** stage 2 runs, **Then** the event is a CANDIDATE only if some forecaster's kept half beats the era's book per trade in every era, AND exceeds that forecaster's 95th-percentile shift null in every era. The candidate is labelled MECHANICAL if the mechanical forecaster passes, else FORECAST.
2. **Given** a survivor, **When** its perfect bit is degraded by seeded random flips at increasing rates, **Then** the balanced accuracy at which its late and E0 gains fall to the 95th-percentile null is reported as its break-even, beside the best achieved balanced accuracy.
3. **Given** no survivor passes, **When** the verdict is written, **Then** it reads NO_CANDIDATE.

### Edge Cases

- **A trade with missing bars between t and t + h**, or a bar that is not data_ok: unmatched for that event and horizon. An event matched on fewer than 90% of trades in any era is excluded, with reason `coverage`.
- **Events that almost always or almost never happen within h:** a base rate on matched trades below 10% or above 90% is excluded, with reason `degenerate`. Slow pairs such as close vs ema200 at h = 4 are the expected cases.
- **Events already crossed at t:** the event is "a crossing occurs in (t, t + h]". A bar's side is "at or above" when a − b ≥ 0, else "below", so a series clipped at its threshold (bb_position at ±1) still crosses when it reaches it.
- **Several crossings within h:** the event fires if at least one crossing in the stated direction occurs. A "net side at t + h differs from side at t" variant is out of scope.
- **Duplicate series across class prefixes** (for example, PSAR:ema200 and base:ema200): one event per distinct underlying pair. Duplicates whose crossing bars agree on more than 99% are reported once, with the aliases listed.
- **Price-level pairs** (MA vs MA, close vs MA): kept. Their crossings are tied to the trade's own move, and the return-stratified gain exists for exactly this case.
- **Series computed from OHLC that are not in the cache** (zero-lag EMA): they must be causal. A truncation test proves each value at t is unchanged when data after t is removed.
- **Trades near the cache end** (2026-09-06) whose t + h lies beyond it: unmatched for that horizon.
- **E0 trades** come from a book whose exits use Y22 weights trained on later data, so E0 is descriptive for the model, exactly as in 044 and 045.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The screen MUST use exactly 045's width-book trade table (044's off arm: 15 walk-forward folds plus the four 2022 quarters, 1583 trades) and its eras (early f00–f07, late f08–f14, E0 = 2022). It MUST run no backtest and train no NN model.
- **FR-002**: Each trade's signal bar t MUST be the candle 15 minutes before its open. An event at horizon h MUST be "at least one crossing in the stated direction (up or down) of series a through series b within bars t+1 … t+h on the same pair". The horizons are h ∈ {4, 16, 48, 96}.
- **FR-003**: Events MUST come from a committed grammar with four families:
  - (a) fast vs slow within a family: EMA, SMA and TEMA short vs long; a zero-lag EMA pair computed from OHLC; close vs ema200; tenkan vs kijun.
  - (b) line vs signal or zero: MACD vs signal; PPO, APO, AO, TRIX and KST vs zero; TSI vs its signal; WTO wt1 vs wt2; Vortex VI+ vs VI−; Aroon up vs down; DI+ vs DI−.
  - (c) oscillator vs canonical threshold: RSI 30 and 70; CCI −100 and +100; MFI 20 and 80; STC 25 and 75; Fisher (both cache variants, which are scaled to ±1 in the cache) at −0.9, 0 and +0.9; z-score ±2; guard_metric ±0.9; bb_position −1 and +1 (the cache scales it to [−1, 1]; its 0 level is the close-vs-middle-band positive control).
  - (d) price vs level: PSAR flip; close vs Ichimoku cloud top and bottom; close vs Bollinger middle.

  The grammar's list MUST be fixed in the pre-registration. Adding an event after stage 1 has read any P&L makes it exploratory and keeps it out of the verdict.
- **FR-004**: Net per trade MUST be the recorded profit (fee already charged) minus 5 bp per side of slippage on the stake (net5), as in 045. A figure at 15 bp per side MUST be reported beside it.
- **FR-005**: Stage 1 MUST choose the event's kept side (fires / does not fire) on early only. It MUST score late and E0 by gain = mean net5 of the kept-side trades minus the era's mean net5 per trade.
- **FR-006**: Stage 1 MUST also compute the return-stratified gain: the trades are split into deciles per era of the trade's own forward return over the same h bars from t, and the kept-side gain is averaged over the deciles (amended before registration: terciles let a pure return-sign proxy pass).
- **FR-007**: Stage 1's null MUST be, per event and horizon, 1000 circular shifts of the event bit within each era over trades in time order. The kept side MUST be re-chosen on early for every shift, and both the raw and the stratified gains MUST be recomputed on every shift.
- **FR-008**: An event × direction × horizon passes stage 1 only if both its raw and its stratified gains exceed their nulls' 99th percentile in BOTH late and E0. The expected number of chance passes MUST be reported.
- **FR-009**: Instrument checks MUST run before any event result is read, and a failure MUST set the verdict to INSTRUMENT_FAILED:
  - (a) native-difference agreement ≥ 99.9% (US1 scenario 3);
  - (b) every OHLC-computed series passes the truncation causality test on at least 1000 random bars per pair;
  - (c) the positive control's raw gain passes stage 1 at h = 4 and h = 16;
  - (d) the negative control fails stage 1 at every horizon;
  - (e) 045's trade table is read unchanged (row count, and a hash of pair, open date and profit).
- **FR-010**: Stage 0 MUST fit, for every eligible event × direction × horizon, a mechanical forecaster of the event bit from present-state geometry only:
  - the gap a − b;
  - its 1- and 4-bar change;
  - the gap over ATR;
  - the gap over its 96-bar rolling standard deviation;
  - the bars since the last crossing;
  - for families (a) and (d), the close move needed to close the gap within one bar.

  It MUST report balanced accuracy per era on the matched trades and on all gbb-candidate bars (descriptive).
- **FR-011**: All forecasters MUST be trained walk-forward on tradeable gbb-candidate bars (data_ok, volume > 0) of the 10 pairs whose h-bar outcome ends before the test window starts. They MUST refit per test window, and any scaling MUST be fitted on the training rows only (045 FR-012).
- **FR-012**: For each stage-1 survivor, stage 2 MUST:
  - split that window's trades by each forecaster's bit (mechanical; challenger I = mechanical + the untagged 037 value columns; challenger N = mechanical + the new-information inputs), keeping the stage-1 side;
  - pass the event only if the kept half's gain over the era's book per trade is > 0 in every era AND above that forecaster's 95th-percentile shift null in every era;
  - label a pass MECHANICAL if the mechanical forecaster passes, else FORECAST.
- **FR-013**: Stage 2 MUST report each survivor's break-even balanced accuracy. The perfect bit is flipped at seeded random rates (0 to 50% in 2.5% steps, 200 seeds each), and the break-even is the balanced accuracy at which the median late or E0 gain falls below the 95th-percentile null. It MUST be reported beside each forecaster's achieved balanced accuracy.
- **FR-014**: The rules, thresholds, seeds, grammar, controls and candidate rule MUST be committed in a pre-registration before stage 1 computes any P&L statistic. Every stage MUST refuse to run if the pre-registration is missing or changed, or while a freqtrade backtest is running (one heavy job at a time).
- **FR-015**: The verdict MUST be one of INSTRUMENT_FAILED, NO_CANDIDATE or CANDIDATES(list, each MECHANICAL or FORECAST). It MUST name the stage at which each of the top 20 events by stage-1 statistic stopped.
- **FR-016**: The report MUST state that this is a screen and that offline splits ignore re-sequencing (046 found the clustered-burst wallet ceiling, a re-sequencing effect). It MUST also state that E0 is descriptive for the model, and how many stage-1 survivors are among 045's return-proxy columns.
- **FR-017**: No code under Framework/ and no strategy file MAY change.

### Key Entities

- **Trade**: one width-book trade from 045's table: pair, open time, era, window, net5, net15, signal bar, and forward return at each h.
- **Event**: one grammar entry: family, series a, series b (series or constant), direction, aliases, eligibility per horizon and reason, and a bit per matched trade.
- **Stage-1 row**: event × direction × horizon → kept side, per-era raw and stratified gain, null percentiles, pass.
- **Forecaster**: mechanical / challenger I / challenger N, with the bit predicted per test window and the balanced accuracy per era.
- **Break-even**: per survivor, the flip-rate curve and the break-even balanced accuracy.
- **Verdict**: the overall outcome, and per examined event the stage it stopped at and its label.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Every grammar event × direction × horizon is either scored in the stage-1 table or listed as excluded with a reason. No event is silently missing.
- **SC-002**: All five instrument checks are recorded with their measured values.
- **SC-003**: The mechanical-predictability ranking covers every eligible event at every horizon in all three eras.
- **SC-004**: Re-running every stage from the committed inputs yields byte-identical result files.
- **SC-005**: The whole study completes in under 4 hours of wall time, with one heavy job at a time.
- **SC-006**: The report's first section answers four questions:
  - which crossings are predictable;
  - which are worth knowing beyond the trade's own return;
  - whether any keeps its value under a causal forecast, and whether that forecast is mechanical;
  - why these lists differ.

## Assumptions

- **Trade population:** 045's trade table (results/trades.feather) is the reference population, and equals the w_free width book's trades (044 instrument check).
- **Indicator source:** the 037 harvest cache (2021-01-01 → 2026-09-06, 15m, 11 pairs including BTC) at SimpleStrategies' Parameter defaults (037 pitfall), as in 045.
- **Computed series:** the zero-lag EMA is computed from OHLC at the lengths of the cache's EMACross pair, since it is not in the cache. Other moving-average variants beyond the grammar are out of scope.
- **Thresholds:** the canonical levels in FR-003 are the textbook levels plus the framework's guard ±0.9. Tuning thresholds is out of scope; a candidate's threshold sensitivity is a follow-up.
- **New-information inputs:** the 037 cache's `ni:*` columns, as in 045.
- **What a CANDIDATE means:** only a recommendation for a later pre-registered sizer or filter backtest (as 046 is for 045). That backtest is out of scope.
- **Run order:** 047 runs after 046's arms and verdict are finished; 046's remaining re-registration decision does not block 047's build.
