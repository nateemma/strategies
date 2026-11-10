# Feature Specification: Blind forward check of the 046 burst sizer

**Feature Branch**: `master` (nested strategies repo; no feature branch)

**Created**: 2026-11-10

**Status**: Draft

**Input**: User description: "yes, spec the forward test. I may have messed up the data download, so please check". This follows 046's b150w PASS (PROVISIONAL, 0c7eb287) and the assessment that its evidence is not independent: 045 found the burst split on the same trades in every era.

## Context

046 found that doubling the stake on width-book entries made during a volatility burst (dymi_period < 14 on the signal bar), capital-neutrally, beat the width book:
- +11.99 pp over 15 folds (p 0.0003), at base stake 150 and wallet 2500;
- positive in both halves and in 2022;
- the placebo lost.

None of that evidence is blind. 045 picked dymi_period from 541 columns and read its split on all of these trades.

The 15-minute data now runs to 2026-11-10 15:00 for all 10 trading pairs and BTC. The data check of 2026-11-10 found:
- no gap since July;
- no older candle changed;
- the only break, 2026-08-31 04:00–12:45, is an exchange outage that the original data and the 037 cache already had.

Every 046 class, share and decision was fixed on data that ends on 2026-09-07. Earlier forward checks (control sizer 10-16, NNNC first uses 11-07) ran width-book arms on 2026-09-07 → 11-05, so the book's P&L there has been seen. The burst split on those trades has never been read.

**Power.** This is a blind SIGN check, not a confirmation:
- the in-sample rate (0.73 trades/day) predicts ≈ 47 trades in the window, ≈ 13 of them burst trades;
- the in-sample per-trade paired difference (mean +0.30, sd 2.56 USDT) gives a forward standard error of ≈ 0.38;
- so even a true effect of full in-sample size shows a positive forward difference only ≈ 79% of the time, against 50% under no effect.

A positive result is weak support. A clearly negative one is a warning. Neither promotes or kills the sizer.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Blind sign check on unseen data (Priority: P1)

The researcher wants the burst sizer, the width book and the placebo run with everything frozen at 046's f14 state on 2026-09-07 → 2026-11-10. The frozen state is the weights, width cut, burst share, stake weights, base stake and wallet. The researcher wants a pre-registered reading of whether the sizer's sign holds on data no decision has seen.

**Why this priority**: it is the only blind evidence available for 046 before the 036 cost gate opens.

**Independent Test**: run the three forward arms and the instrument; the reading is computed from their trades alone.

**Acceptance Scenarios**:

1. **Given** the frozen f14 classes on the forward window, **When** the arms run, **Then** the sizer's and placebo's trades are identical to the width book's on (pair, open date, close date) for at least 98% of the width book's trades, and the neutral arm reproduces the width book exactly.
2. **Given** the forward trades, **When** the reading is computed, **Then** it is exactly one of:
   - CONSISTENT: sizer − width > 0 AND placebo's difference < sizer's;
   - INCONSISTENT: sizer − width < 0 and its 90% bootstrap interval excludes 0;
   - INCONCLUSIVE: anything else, including fewer than 5 burst trades.
3. **Given** the instrument fails, **When** the reading is written, **Then** it is INSTRUMENT_FAILED and no forward P&L difference is reported.

### User Story 2 - Does the burst still mark better trades (Priority: P2)

Separately from sizing, the researcher wants to know whether burst entries still earn more per unit of stake than calm entries on the width book's own forward trades, as they did in every in-sample era. The in-sample figures were 213 vs 111 bp early, 120 vs −11 bp late, and 98 vs −79 bp in 2022.

**Why this priority**: it is the mechanism. It uses the same trades and is descriptive, but it is not limited to the sizer's own P&L difference.

**Independent Test**: from the width book's forward trades and their burst flags, report per-stake mean return for burst and calm trades with bootstrap intervals.

**Acceptance Scenarios**:

1. **Given** the width book's forward trades, **When** the mechanism table is computed, **Then** it reports n, the mean profit ratio (bp) and its 90% interval for burst and calm trades, and their difference.

### Edge Cases

- **Trades still open at the window end** (2026-11-10): force-closed by the backtest. Their count is reported, and they are kept, as freqtrade does.
- **The share of burst trades drifts** from the in-sample 0.25–0.31: the stake weights stay frozen at f14's share. The forward share and the realised capital ratio are reported; capital outside ±15% of the width book's is a warning, not an instrument failure, because the share is frozen by design.
- **The 037 indicator cache ends on 2026-09-06:** the burst-tag check uses an independent recomputation of dymi_period on the forward bars, not the cache.
- **The 08-31 outage** lies before the window and inside warm-up only.
- **Wallet ceiling:** the 2500 wallet leaves room for 10 burst-sized trades (046). The share of entries blocked for balance is reported.
- **Thin-candle pairs** (AAVE, DOT, BCH have 55–86% zero-volume 15-minute candles on binance.us in 2026) are unchanged from in-sample. The liquidity cap handles them as it did in-sample.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The window MUST be 2026-09-07 00:00 → 2026-11-10 00:00 (UTC), on the 10-pair walk-forward universe with BTC as before, at 046 b150w's base stake 150 and wallet 2500.
- **FR-002**: Every arm MUST use fold f14's frozen state: its weights (no training; strict evaluation refuses to train), width cut, burst share and stake weights, and the strategy parameters of the 046 b150w run. The generated classes MUST differ from f14's only in names and test range. Their model key MUST equal f14's, and this MUST be recorded before the run.
- **FR-003**: Arms:
  - the width book (control);
  - the burst sizer;
  - the placebo (same stake rule, seeded hash flag);
  - the neutral sizer (weights 1, 1) for instrument identity.
- **FR-004**: Instrument checks MUST pass before any forward P&L difference is read:
  - (i) the neutral arm reproduces the width book's trades and profit exactly;
  - (ii) on matched trades, burst trades' realised stake multiplier exceeds calm trades' (pooled);
  - (iii) the burst tag equals an independent recomputation of dymi_period < 14 on the signal bar on ≥ 99% of trades;
  - (iv) the sizer's and placebo's entries match ≥ 98% of the width book's;
  - (v) the data check — the forward window has no gap longer than one hour on any traded pair, and no candle before 2026-09-07 differs from the 037 cache — is recorded as passed.
- **FR-005**: The primary reading MUST follow User Story 1, scenario 2. The bootstrap MUST resample trades (paired), with 10,000 resamples and seed 48.
- **FR-006**: The report MUST show, beside the reading:
  - the forward totals (pp) per arm;
  - the trade counts and burst count;
  - the realised multipliers and capital ratio;
  - the blocked-entry share;
  - the per-stake burst/calm table (User Story 2);
  - the same table at 15 bp per side;
  - the power statement from the Context.
- **FR-007**: The rules MUST be committed in a pre-registration before any forward arm runs, and the analysis MUST refuse if it is missing or changed.
- **FR-008**: Nothing is adopted or promoted. The report MUST say that CONSISTENT is weak support (P ≈ 0.79 vs 0.50), and that promotion waits for the 036 cost model and is the user's decision.
- **FR-009**: No code under Framework/ and no existing strategy behaviour MAY change. Only generated forward classes, plans and the analysis are added.

### Key Entities

- **Forward arm**: frozen-f14 class, config, plan, and trades on the window.
- **Forward trade**: pair, open/close date, stake, profit, profit ratio, burst tag, recomputed burst flag.
- **Reading**: CONSISTENT / INCONSISTENT / INCONCLUSIVE / INSTRUMENT_FAILED, with the paired difference and its 90% interval.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: All four forward arms complete on the window with no training triggered and with model keys equal to f14's.
- **SC-002**: All instrument checks are recorded with measured values, before the reading.
- **SC-003**: The reading is produced exactly by the pre-registered rule, and the report states the power caveat in its first section.
- **SC-004**: The whole check (generation, runs, analysis) completes in under 30 minutes with one heavy job at a time.

## Assumptions

- **Data:** the 15-minute data checked on 2026-11-10 (last candle 15:00) is final for this check. The 1m files (ending 08-21) and the non-whitelist pairs are not used.
- **Frozen state:** f14 (train to 2026-06-14, test to 2026-09-07) is the latest fold and therefore the state that would trade today. Retraining for the forward window is out of scope.
- **Cost model:** the 036 cost model is not open. Costs are the backtest fee and liquidity cap, with 15 bp per side shown.
- **Scope:** the exploratory cs_aro / all3k variants are a separate study.
- **Suspension:** the NNNC suspension stays lifted for 046 and its follow-ups only, on the user's go-ahead of 2026-11-10.
