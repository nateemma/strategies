# Feature Specification: non-linear-noisy — state-space filters for noisy, non-linear market signals

**Feature Branch**: `master` (nested strategies repo; no feature branch)

**Created**: 2026-11-10

**Status**: Draft

**Input**: User description: "Let's start a new study, call it non-linear-noisy." The user supplied notes on Kalman filters and modern variants (UKF, particle filters, EnKF, deep state-space models) for de-noising indicators, anticipating crossings and long-only regime filtering. Their requests:
- "at the very least … a tool where I can visualize the approaches";
- "spec it as 049 and run through the process. NNNC suspension does not apply here";
- "our current implementation of the kalman filter just recalculates the entire history every time … make it rolling-friendly";
- "add a research step to see what the online literature says".

## Context

The notes make three claims:
1. A Kalman-filtered price makes EMA crossovers far less whipsaw-prone.
2. A filter's velocity state can anticipate MACD crossings.
3. A filtered trend slope with its certainty is an adaptive long-only regime filter.

Prior work bears on each:
- **Claim 1:** a steady-state local-level Kalman filter is an EMA, and a local-linear-trend filter is Holt's method (038: trend timing +10–25 bp, below the 30 bp round trip). Smoothness is bought with lag, so claim 1 must be tested at matched lag, not on smoothness.
- **Claim 2:** 047 found crossings 85–95% predictable from present geometry, but that predictable part has no P&L value beyond the trade's own return. Its one survivor needs a 0.67 balanced accuracy forecast.
- **Claim 3**, and filter-derived *present-state* quantities used as sizers or gates, target open problems: the 2022 bear (the long-only book loses ~12% there), and 046's volatility-burst sizing lead.

The previous Kalman strategy (`binanceus/FBB_KalmanSIMD`, deleted in the 2026-04-09 consolidation) re-ran the filter and smoother over a rolling window at every bar, re-standardising each window. Its cost grew with bars × window, and its state could not carry from bar to bar.

This is an offline study plus a visualization tool. No strategy default changes. A survivor becomes a lead for a later pre-registered backtest.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - A causal, rolling state-filter library (Priority: P1)

The researcher wants a set of state-space filters that run causally and incrementally on 15-minute bars: each new candle updates the state in constant time. Running the filter in chunks must give exactly the same output as one pass over the whole history, so the same code serves backtests, plots and live runs without recomputing history.

**Why this priority**: every other story uses it, and the user's main complaint about the old implementation is that it recomputed everything.

**Independent Test**: run each filter once over a full series, then again in random chunks carrying the state; the outputs are identical. Truncating the series at any bar leaves every earlier output unchanged. The local-level filter's steady state equals an EMA with the matching smoothing constant.

**Acceptance Scenarios**:

1. **Given** a price series and any split into chunks, **When** a filter is updated chunk by chunk, **Then** every output equals the single-pass output exactly (or within 1e-9 relative for floating-point reductions).
2. **Given** 1000 random truncation points per pair, **When** each filter is re-run on the truncated series, **Then** its value at the truncation bar equals the full-run value.
3. **Given** a full 15-minute history of one pair (~200k bars), **When** all filters run once, **Then** the run completes in under 10 seconds per filter. A one-candle update takes under 1 millisecond per filter per pair.
4. **Given** a filter whose parameters are fitted, **When** fitting is invoked for a test window, **Then** only data before that window's start is used.

---

### User Story 2 - See the approaches on a chart (Priority: P1)

The researcher wants to plot any pair and range with the filters overlaid, as with the 038 forecast plot:
- **Main chart:** close; the filtered level; EMAs on raw price vs on filtered price, with their crossing markers.
- **Panels:**
  - trend velocity with its ±2σ band;
  - MACD on raw vs filtered price, plus the filter's projected crossings;
  - regime probabilities (interacting multiple models);
  - the innovation "surprise";
  - changepoint run length / break probability;
  - the time-varying beta to BTC;
  - a particle filter's turbulent-regime probability.

The researcher also wants a page showing the lag-versus-false-crossing frontier of every smoother.

**Why this priority**: the user asked for the tool "at the very least", and it lets the researcher judge each approach visually before any statistics.

**Independent Test**: produce the plot for one pair and a 14-day range, and the frontier page, from the library alone.

**Acceptance Scenarios**:

1. **Given** a pair and a date range, **When** the plot command runs, **Then** an interactive chart with the main overlay and the listed panels is produced, with no training and no trades.
2. **Given** the library, **When** the frontier page is generated, **Then** it shows, for each smoother family and smoothing level, the mean lag and false-crossing rate on the 10 pairs, with EMA as the reference curve.

---

### User Story 3 - Do the notes' claims hold, and do any filter quantities split the width book's trades? (Priority: P2)

The researcher wants pre-registered, offline answers, reusing the 045/047 machinery on the width book's 1583 trades and eras:
- **(a) Whipsaw frontier:** does any filter-based crossover beat EMA crossovers at matched lag in every era?
- **(b) Crossing anticipation:** does a filter's projection forecast 047's crossing events better than 047's mechanical baseline? Does it reach the break-even accuracy for 047's survivor?
- **(c) Present-state splits:**
  - which filter quantities split the trades by P&L beyond the trade's own return, in late and in 2022?
  - the candidates are slope z-score, surprise, regime probabilities, run length, signal-to-noise, beta and residual, and turbulent probability;
  - how correlated is each with the existing leads (atr_pct_roll, the dymi burst)?
- **(d) Bear-regime gate:** does a market-level slope-certainty or regime gate keep the trades that earn while avoiding 2022's losers, without hurting 2023–26?

**Why this priority**: the deliverable is a ranked lead (or none) for a backtest.

**Independent Test**: each of (a)–(d) runs alone from the library and 045's trade table and writes its own result file.

**Acceptance Scenarios**:

1. **Given** the frontier, **When** (a) is scored, **Then** each filter family reports its false-crossing rate at the lag of the EMA pairs, per era. It passes only if lower than EMA's at matched lag by at least 10% (relative) in every era.
2. **Given** 047's eligible rows, **When** (b) runs, **Then** each row reports the filter projection's balanced accuracy beside 047's mechanical one. 047's survivor reports its forecast-split value against the pre-registered rule.
3. **Given** each present-state quantity, **When** (c) runs, **Then** it passes only if:
   - its raw and return-stratified gains exceed their nulls' 99th percentile in both late and 2022, per 047's rule;
   - the positive control passes and a random control fails;
   - the Spearman with atr_pct_roll and with the burst flag is reported.
4. **Given** each gate, **When** (d) runs, **Then** it passes only if the kept trades' gain over the era's book is > 0 and above the shift null's 95th percentile in every era, per 045's stage-3 rule.

### Edge Cases

- **Gaps:** missing bars or not-data_ok bars (e.g. the 2026-08-31 outage) make the filter step over the gap with a prediction-only step per missing bar. Bars after a gap longer than 4 hours are flagged.
- **Startup:** the first bars of a pair, before the covariance settles, are flagged as warm-up and excluded from scoring (a fixed number of bars, pre-registered).
- **Zero-volume flat candles** (55–86% on some pairs): the filters see them as observations. Robust and adaptive variants are expected to cope, and the plot shows them.
- **Parameter fits that fail to converge:** fall back to pre-registered default parameters, and record the fallback.
- **Live buffers** (~920 bars) start mid-history: the rolling state must survive a restart by re-initialising from the buffer. The difference from a full-history run decays below 1e-6 relative within the warm-up.
- **Particle filter randomness:** fixed seeds; results reproducible bit-for-bit for a given seed.
- **The BTC beta** needs BTC aligned to each pair's bars; a bar missing in either is a prediction-only step.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The library MUST provide these causal filters, each with a constant-time single-step update and a persistent per-pair state:
  - local level (Kalman);
  - local linear trend (level + velocity);
  - level + velocity + acceleration;
  - a robust (heavy-tailed) Kalman variant;
  - an adaptive-noise Kalman variant (online noise estimation, exposing signal-to-noise);
  - an interacting-multiple-model filter with at least a trending model (persistent velocity) and a choppy model (velocity mean-reverts to zero each bar: no persistent drift), plus a turbulent variant;
  - Bayesian online changepoint detection;
  - a Hamilton filter for 2-state Markov-switching variance of returns (filtered probabilities only; added after the literature review);
  - a time-varying beta of each pair's returns on BTC's;
  - a bootstrap particle filter for a two-regime (calm / turbulent) volatility model.
- **FR-002**: Every filter MUST give identical output whether run in one pass or in chunks with carried state (US1 scenario 1), and MUST pass the truncation causality test (US1 scenario 2). No smoother (backward pass) may feed any output.
- **FR-003**: Filters MUST work on log price (or log returns) at a fixed scale. No per-window re-standardisation.
- **FR-004**: Parameter fitting (noise variances, model parameters) MUST use only data before the window being scored. Fitted parameters MUST be recorded per pair and window, with defaults when fitting fails.
- **FR-005**: The visualization tool MUST plot any pair and range with the main overlay and panels of US2, and MUST produce the frontier page. It MUST run without training any model and without placing trades.
- **FR-006**: Screen (a) MUST define lag and false crossings in the pre-registration before any screen result is read:
  - **lag:** the delay to the same crossing of a centred reference pair, an evaluation-only target;
  - **false crossing:** one that reverses within a fixed number of bars.

  It MUST compare at matched lag.
- **FR-007**: Screen (b) MUST score filter projections on 047's event rows with 047's balanced-accuracy definitions, and the survivor with 047's forecast-split and break-even rules.
- **FR-008**: Screen (c) MUST use 047's stage-1 rule: kept side chosen on early; raw and decile-stratified gains above p99 in late and 2022; the same seeds and nulls; a positive control (the trade's own forward-return bit) and a random control. Each quantity's bit is its value at the signal bar above the pooled median over matched trades.
- **FR-009**: Screen (d) MUST evaluate each gate as a split of the width book's trades by the gate state at the signal bar. Its pass rule is 045 stage 3's (gain > 0 and above the p95 shift null in every era). It MUST report the 2022 loss avoided and the 2023–26 gain forgone.
- **FR-010**: A literature review MUST be written before the plan's design decisions are fixed. The decisions MUST cite it where it bears on them: what the evidence says about each approach for trading, sizing, gating and whipsaw reduction.
- **FR-011**: The rules, thresholds, seeds and controls of (a)–(d) MUST be committed in a pre-registration before any screen reads a P&L or frontier statistic. Each screen MUST refuse to run otherwise.
- **FR-012**: The verdict MUST be one of INSTRUMENT_FAILED / NO_CANDIDATE / CANDIDATES(list, each labelled SIZER, GATE or SIGNAL), and MUST answer the notes' three claims explicitly.
- **FR-013**: No code under Framework/ and no existing strategy's behaviour MAY change. The plot strategy is plot-only and is never used for trading.

### Key Entities

- **Filter**: name, parameters, state (vector, covariance or particle set, last bar time), outputs per bar.
- **Fit**: pair, window, parameters, fit log-likelihood, converged or fallback.
- **Smoother curve** (frontier): family, smoothing level, era, mean lag, false-crossing rate.
- **Quantity**: a filter output used as a present-state feature, with a bit per trade.
- **Gate**: a market-level filter state and the trades it keeps.
- **Verdict**: outcome, candidates with labels, and answers to claims 1–3.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Every filter passes its incremental-equals-batch and causality tests on all 10 pairs plus BTC.
- **SC-002**: The full-history run of all filters for all pairs completes in under 5 minutes. A one-candle update for all filters on one pair takes under 10 ms.
- **SC-003**: The researcher can produce the plot for any pair and a 14-day range in under 1 minute, and the frontier page in under 5 minutes.
- **SC-004**: Screens (a)–(d) and the verdict complete in under 2 hours in total, and re-running them gives identical result files (wall times excepted).
- **SC-005**: The report's first section answers, with numbers, whether each of the notes' three claims holds for this book. It also lists which filter quantities (if any) are sizer or gate leads.

## Assumptions

- **Population and statistics:** 045's trade table (1583 width-book trades, eras E0 = 2022, early, late) and 047's statistics are reused unchanged.
- **Data:** 15-minute OHLCV from the binance.us files and the 037 cache (to 2026-09-06). The screens use the cache's window; the plot tool may use the newer files.
- **Excluded approaches, documented:**
  - UKF/EKF are excluded unless the literature review identifies a non-linear state model with evidence; there is no physical model of price dynamics.
  - EnKF is unnecessary at 10 assets; the time-varying-beta filter covers the multi-asset idea.
  - Deep state-space models (Mamba) are out of scope (the information-ceiling lesson).
- **Suspension:** the NNNC suspension does not apply (user, 2026-11-10). This is a study of filters on prices and of the model-free width book's trades, with no NNNC backtest.
- **What a CANDIDATE means:** only a lead. Any backtest is a later, separately pre-registered study.
