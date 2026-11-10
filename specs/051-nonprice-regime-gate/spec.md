# Feature Specification: Non-price market regime gate for the width book

**Feature Branch**: `master` (nested strategies repo; no feature branch)

**Created**: 2026-11-10

**Status**: Draft

**Input**: User description: "spec a regime gate study. Is the required data available from online or the live study?"

## Context

The width book (model-free gbb reversion entries, the base of cs_aro) loses about 12% in 2022. Seven price-only
studies (045–050 and the DMD addendum) found no gate that cuts 2022's losses without giving up more in 2023–26:
slope / trend gates (049), state-space regime probabilities (049), Koopman spectra and the cross-sectional DMD
regime gate (050). The literature reviews for 049 and 050 point the same way. Price-derived regime signals mostly
re-measure the volatility state, and a reversion book buys falling prices by design. A bear-regime fix needs
information the book doesn't have: derivatives positioning, order flow, sentiment, liquidity and cross-asset macro.

**Data availability (checked 2026-11-10):**

**Local, from 035's fetch** (verified checksums), for the 10 alts:
- Binance global-spot 15m klines with taker buy volume (2021-01 → 2026-09);
- USDⓈ-M premium-index 15m klines, i.e. the perp basis (2021-01 → 2026-09);
- USDⓈ-M 5-minute metrics (2021-12-01 → 2026-09-07): open interest, top-trader and account long/short ratios,
  taker long/short volume ratio.

These are also built into the 17 `ni:*` inputs of the 037 cache. They were screened per trade and as NN inputs in
035, but never aggregated into a MARKET regime state and never tested as a gate.

**Gaps that need a free online fetch:**
- BTC (and ETH) metrics, premium and funding (data.binance.vision);
- alt funding before 2024-04 (local funding files start 2024-04-01);
- Fear & Greed (alternative.me, daily);
- stablecoin supply (DefiLlama, daily);
- macro daily series: DXY, S&P 500, VIX (FRED / yfinance).

**The live recording (036)** holds order-book depth, orders and fills since 2026-10-16 only. It cannot test 2022,
and serves only as a later forward check.

**Out of scope:** paid sources (liquidations, on-chain exchange flows, options skew).

**Is there another bear to test on? (user question, 2026-11-10)** Not as a replacement for 2022:
- **May–Jul 2021 (BTC −55%):** no width-book trades exist. On binance.us only SOL, LTC and BCH traded then (LINK,
  ZEC, NEAR from 2022-01; DOT, AVAX late 2021; XRP absent), and the positioning metrics start 2021-12.
- **2025-10-06 → 2026-07-01 (BTC −54%, call it B25):** the book was PROFITABLE (about +430 USDT over those months).
  So 2022 is the only hostile bear in the data, and B25 is the opposite test. A gate that cuts B25 is keyed on
  "bear market", not on what made 2022 hostile. B25 is added as a pre-registered FALSE-ALARM check.

This is an offline screen on the width book's 1583 trades (045's table, eras E0 = 2022, early, late), with 049's gate
rule and baselines. It changes no strategy. A candidate gate becomes a separately pre-registered backtest, then a
forward check on the live recording.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - A causal market-regime dataset (Priority: P1)

The researcher wants one causal, timestamped market-regime table on the 15-minute grid, from 2021-12 to 2026-09.
Each value must be known at the time it is stamped, so publication lags and daily closes are respected.

**What it aggregates:**
- **Positioning** across the 10 alts plus BTC (median and BTC separately): funding level and its 30-day z-score,
  the perp premium (basis), the 7-day open-interest change, long/short ratios, taker buy/sell imbalance;
- **Global-spot order flow:** the taker buy share and its cumulative delta;
- **Sentiment:** Fear & Greed;
- **Liquidity:** 30-day stablecoin supply growth;
- **Macro:** DXY, S&P 500 and VIX levels and 20-day trends.

**Why this priority**: no gate can be tested without it, and its causality is the main risk.

**Independent Test**:
- every series shows its source, coverage and missing share;
- a truncation test shows no value at time t changes when data after t is removed;
- daily sources are applied only from the next bar after their publication time.

**Acceptance Scenarios**:

1. **Given** the local 035 data and the fetched sources, **When** the dataset is built, **Then** each variable reports
   its first and last timestamp, its coverage of the trades' signal bars per era (≥ 95% required to be scored), and
   checksums or row hashes of the raw inputs.
2. **Given** a daily source dated D (a close or a publication), **When** it is aligned, **Then** it is available from
   D + 1 day 00:00 UTC at the earliest. Macro closes are taken at their market close plus a pre-registered delay;
   weekends and holidays carry the last value.
3. **Given** 1000 random truncation points, **When** the table is rebuilt from truncated raw data, **Then** every
   value at the truncation time is unchanged.

---

### User Story 2 - Which regime variables gate the width book? (Priority: P1)

The researcher wants each pre-registered regime variable, and one pre-registered composite, tested as a gate on the
width book's trades: keep trades when the regime is "not hostile".

**Rules:**
- the rule, direction and threshold are fixed IN ADVANCE from an economic hypothesis and 2021 data only;
- 045's stage-3 rule: kept trades' gain over the era's book > 0 and > p95 of the shift null, in EVERY era;
- the gate must also beat 049's best baseline gates (BTC volatility, BTC drawdown) and the best price-only gate from
  049 / 050, on the 2022 gain;
- it must report the 2022 loss avoided and the 2023–26 gain forgone;
- it must NOT be a false alarm in B25: the excluded B25 trades' net sum must be ≤ 0.

**Why this priority**: it is the question. 2022 is the bear the book can't survive, and 2023–26 must not pay for the
fix.

**Independent Test**: run on the dataset and 045's trades alone; it writes one row per gate.

**Acceptance Scenarios**:

1. **Given** each gate, **When** scored, **Then** it reports kept share, gain against p95 per era, the 2022 loss
   avoided, the 2023–26 gain forgone, and a PASS / FAIL by the rule.
2. **Given** the composite, **When** scored, **Then** its components, signs and weights are exactly as pre-registered.
   The composite is an equal-weight average of z-scored components, signs set by hypothesis, with no fitting to
   trade outcomes.
3. **Given** a passing gate, **When** checked for overlap, **Then** its Spearman with BTC volatility, BTC drawdown and
   atr_pct_roll is reported, and its 2022 gain within volatility strata is shown.

---

### User Story 3 - The same variables as a sizer, and their reach (Priority: P2)

The researcher wants:
- each variable also scored as a split of the trades with 047's rule (raw and decile-stratified, p99, late and
  2022), as a sizer lead;
- a descriptive per-month view of each passing gate over 2022 (did it act at the right times, or once?);
- for any passing gate, its value on the live recording's period, to set up the forward check.

**Why this priority**: a gate that works only through one month of 2022 is a single-episode fit. The sizer view tests
a softer use.

**Independent Test**: from the dataset and trades; a monthly table and a sizer table.

**Acceptance Scenarios**:

1. **Given** a variable, **When** the sizer split runs, **Then** 047's stage-1 result is reported with its controls.
2. **Given** a passing gate, **When** the monthly view is built, **Then** it shows, per 2022 month, the kept share and
   the gain of kept vs excluded trades. A gate whose 2022 benefit comes from a single month is flagged
   SINGLE-EPISODE.

### Edge Cases

- **Coverage gaps:** metrics start 2021-12-01 (2022 is covered); two missing metrics days (ZEC 2023-12-13,
  NEAR 2023-12-18) are carried as missing. XRP is absent from Binance.US until 2023-07, so its 2022 trades don't
  exist, but its futures data still feed the market aggregate.
- **Funding before 2024-04:** fetched. If unavailable, the funding variables are scored only from 2024-04 and flagged
  (no 2022 test).
- **Macro calendars:** weekends and holidays carry the last close. Daylight-saving shifts of the market close are
  handled by using the official close in UTC.
- **Revisions:** a source whose history is revised (sentiment index recomputation, stablecoin backfills) is recorded
  as fetched-at, and the study notes that live values may differ.
- **Multiplicity:** the number of gates is fixed in the pre-registration (≤ 20) and the expected chance passes are
  reported. The composite is the primary test.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The study MUST inventory and document each data source: origin, licence or terms, coverage, refresh,
  and whether it is local (035), fetched, or live (036). The fetch MUST verify checksums where published.
- **FR-002**: The regime dataset MUST be causal, on the 15-minute grid, with publication-time alignment for daily
  sources. It MUST pass the truncation test (US1).
- **FR-003**: The pre-registration MUST fix, before any gate statistic is computed:
  - every variable, its transform, its gate direction (from a stated economic hypothesis and the literature check)
    and its threshold: a natural level (e.g. Fear & Greed ≥ 75, stablecoin growth < 0, SPX < 200-day MA) or a
    causal trailing z-score / rank (e.g. z > 1). Nothing is fitted on 2021, because the metrics only start
    2021-12 (amended 11-10);
  - the composite's components, signs and weights;
  - the rules and the baselines.
- **FR-004**: Gates MUST be scored with 045's stage-3 rule (every era). A CANDIDATE MUST also beat the 2022 gain of
  049's best baseline gate and of the best price-only gate (049 / 050), and MUST NOT be SINGLE-EPISODE or a B25 false
  alarm.
- **FR-005**: Each variable MUST also be scored as a sizer split with 047's stage-1 rule and controls.
- **FR-006**: The report MUST state the 2022 loss avoided and the 2023–26 gain forgone for every gate, and the overlap
  of any passing gate with volatility (Spearman; within-strata gain).
- **FR-007**: A literature check MUST precede the hypotheses: what is known about funding, basis, open interest,
  long/short ratios, sentiment and stablecoin liquidity as crypto regime indicators, and their sign.
- **FR-008**: The live recording MUST NOT be used for the 2022 test. A forward-check plan for a candidate MUST be
  written (what the live data adds, minimum duration).
- **FR-009**: No Framework / strategy change. Fetched raw data stays uncommitted under `user_data/data/external/`
  with a manifest. Derived tables are committed only if small.

### Key Entities

- **Source**: name, origin, coverage, cadence, publication lag, checksum, local / fetched / live.
- **Regime variable**: definition, transform, alignment, coverage per era.
- **Gate**: variable, direction, threshold, rationale; its result row.
- **Composite**: components, signs, weights.
- **Verdict**: CANDIDATES (gates / sizers) or NO_CANDIDATE, with the overlap and single-episode checks.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Every variable used reports ≥ 95% coverage of the trades' signal bars in each era, or is excluded with a
  reason.
- **SC-002**: The dataset passes the truncation-causality test.
- **SC-003**: Every gate's 2022 loss avoided and 2023–26 gain forgone are reported. The verdict states plainly
  whether any non-price gate does what the price-only gates couldn't.
- **SC-004**: The fetch, build and screens complete in under 2 hours; re-runs are identical.
- **SC-005**: For any candidate, the report gives a forward-check plan on the live recording, with a minimum duration
  and a power statement.

## Assumptions

- **Population and rules:** 045's trade table and eras, 047 / 045 rules and 049's gate baselines are reused unchanged.
- **Data:** Binance futures data (data.binance.vision) stands in for derivatives positioning across the market. The
  book trades binance.us spot, but positioning on the larger venue is the market's regime.
- **Out of scope:** paid data (liquidations, on-chain flows, options skew); learned / fitted regime models (the
  composite is equal-weight with signs set by hypothesis); intraday macro.
- **Suspension:** the NNNC suspension does not apply. This is an offline study of the model-free book's trades
  against external data.
