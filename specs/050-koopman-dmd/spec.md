# Feature Specification: Koopman / dynamic-mode-decomposition regime and projection screen

**Feature Branch**: `master` (nested strategies repo; no feature branch)

**Created**: 2026-11-10

**Status**: Draft (amended after the literature review, specs/050-koopman-dmd/literature.md)

**Input**: User description: "new study (somewhat related) … modelling non-linear systems" — the user's Google Doc
"Understanding Z-Transforms in Control Theory / Modelling Non-Linear Dynamic Systems" (a Gemini conversation). It
covers Lyapunov functions and their stochastic version, control barrier functions, Koopman operator theory via
EDMD, Neural ODEs and PINNs. "Can you evaluate and create a spec? Does this need literature research?"

## Context

The source proposes Koopman operator theory for long-only crypto, in three steps:
1. **Lift** the state with a dictionary of observables (returns, squared returns, moving-average spreads,
   cross-terms).
2. **Fit** a linear operator K on rolling windows with extended dynamic mode decomposition (EDMD), K = Z₂Z₁⁺.
3. **Use** K in two ways:
   - (a) project E[ψ(x_{t+k})] = Kᵏψ(x_t) and hold long while the projected path slopes up;
   - (b) a regime filter from K's eigenvalues. The source reads |λ| < 1 as decaying, |λ| = 1 as a random walk and
     |λ| > 1 as explosive, and says to enter long "when the dominant eigenvalues signal an active, stable upward
     trend mode (|λ| ≥ 1 with positive imaginary components)".

**Assessment against prior work (to be confirmed by the literature review):**
- **EDMD is linear least squares on lifted features.** On a dictionary of returns and indicator transforms, (a) is
  an iterated linear forecast from the same information as 038 and 045. 038 found no return forecast that beats a
  30 bp round trip at 1–96 bars. 045 found the future of ~540 indicator columns not forecastable beyond
  persistence. Expectation: (a) fails.
- **The eigenvalues are persistence and oscillation measures of a rolling linear model.** They carry no direction:
  a positive imaginary part means rotation, not "upward". The source's rule (b) is ill-posed as stated.
  - Spectral quantities could still be regime *features*: spectral radius (persistence), the dominant mode's
    damping and period, and mode energy.
  - Their sibling, a rolling AR(1) / variance-ratio persistence measure, must be beaten.
  - 049 found that price-derived trend gates hurt this book, which buys mean-reversion dips.
- **Out of scope, with reasons:**
  - **Lyapunov functions, the stochastic Lyapunov theorem and control barrier functions** are for proving stability
    or enforcing safety limits of a known controlled system (AMMs, market-maker inventory). They are not
    predictive signals. The framework already enforces exposure and liquidity caps.
  - **Neural ODEs:** their advantage is irregular sampling, and our 15-minute bars are regular. They are also costly
    to train, and the information-ceiling lesson applies.
  - **PINNs:** there is no governing PDE for spot prices.

This is an offline study plus visualization, reusing 049's machinery (rolling-filter conventions, 047/045 rules,
the width book's 1583 trades). No strategy default changes.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - A causal, rolling DMD/EDMD library (Priority: P1)

The researcher wants a causal, incremental Koopman/DMD estimator on 15-minute bars:
- a dictionary of observables built from past bars only;
- a windowed (or exponentially forgetting) least-squares operator updated per bar in constant time;
- rank truncation and ridge regularisation;
- per-bar outputs: the eigenvalues, the spectral radius, the dominant mode's modulus, damping and period, the
  energy of each mode, and the k-step projection of the return observable.

Chunked updates must equal a single pass, and nothing may use future bars.

**Why this priority**: every other story uses it. It follows 049's rolling-friendly convention, which the user asked for.

**Independent Test**:
- on a simulated linear system with known eigenvalues, the estimator recovers them;
- chunked equals batch;
- truncation leaves earlier outputs unchanged;
- a one-bar update is fast.

**Acceptance Scenarios**:

1. **Given** a simulated AR(2) / damped-oscillator series with known roots, **When** the estimator runs, **Then** the
   recovered dominant eigenvalue matches the true root within 0.02 in modulus and 5% in period.
2. **Given** any split into chunks, **When** updated chunk by chunk, **Then** the outputs equal the single pass
   (within 1e-9 relative).
3. **Given** 1000 random truncation points per pair, **When** re-run truncated, **Then** each value at the truncation
   bar equals the full-run value.
4. **Given** one pair's full history, **When** the estimator runs, **Then** it completes in under 60 s, and a
   one-candle update takes under 5 ms.

---

### User Story 2 - See the spectra on a chart (Priority: P1)

The researcher wants to plot any pair and range with:
- the source's projected path (Kᵏ projection of the return observable, cumulated) on the price;
- panels of the spectral radius, the dominant mode's modulus, period and damping, and the source's eigenvalue-rule
  state;
- the baseline persistence measures (rolling AR(1) coefficient, variance ratio) for comparison.

The researcher also wants a page showing the eigenvalues on the unit circle over time, with a time slider.

**Why this priority**: the user expects a visual tool for each approach (as for 038 and 049).

**Independent Test**: produce the plot for one pair and 14 days, and the unit-circle page, from the library alone.

**Acceptance Scenarios**:

1. **Given** a pair and a range, **When** the plot command runs, **Then** the chart shows the overlay and the
   panels, and it never trades.
2. **Given** the library, **When** the eigenvalue page is generated for a pair and range, **Then** it shows the
   eigenvalues per bar on the complex plane, with the unit circle and a time slider.

---

### User Story 3 - Do the source's claims hold on the width book? (Priority: P2)

The researcher wants pre-registered offline answers, reusing 045/047/049:
- **(a) Projection:** does the Kᵏ projection of the return observable (k = 4, 16, 48) forecast the trade's direction,
  and split the width book's trades, beyond a rolling AR / Hankel baseline with the same information?
- **(b) Spectral regime features:** do the spectral radius, the dominant damping or period, or mode energy split
  the trades? The test is 047's rule (raw and decile-stratified p99 in late and in 2022). They must also beat the
  persistence baselines (rolling AR(1) coefficient of returns, variance ratio) and the volatility baselines
  (atr_pct_roll, the dymi burst).
- **(c) Eigenvalue gate:** does the source's gate pass 045's stage-3 rule on the width book, on the trade's own pair
  and on BTC? The gate allows trading when the dominant eigenvalue has |λ| ≥ 1 and a positive imaginary part.
  Pre-registered variants are spectral radius ≥ 1, and the dominant mode decaying (|λ| < 1). Each must beat the
  049 baselines' result in 2022.

**Why this priority**: the deliverable is a lead or none, and an explicit answer to each claim.

**Independent Test**: each of (a)–(c) runs alone from the library and 045's trade table.

**Acceptance Scenarios**:

1. **Given** the projections, **When** (a) runs, **Then** each k reports balanced accuracy on the trades' own
   k-bar return per era beside the AR baseline's, plus the forecast-split result (045 stage 3).
2. **Given** each spectral quantity, **When** (b) runs, **Then** it reports 047's stage-1 result, its Spearman with each
   baseline, and its gain within burst strata.
3. **Given** each gate, **When** (c) runs, **Then** it reports the kept share, gain against the p95 null in every era,
   the 2022 loss avoided and the 2023–26 gain forgone.

### Edge Cases

- **Warm-up:** the window is not yet full at a pair's start, or after a gap longer than 4 h. These bars are flagged
  and excluded from scoring.
- **Degenerate fits:** rank-deficient or ill-conditioned lifted matrices (constant observables, zero-volume flat
  candles) are handled by truncation and ridge. A fit with condition number above a pre-registered bound is flagged,
  and its outputs are NaN.
- **Eigenvalue sorting:** "dominant" means the largest modulus, ties broken by the larger mode energy. Conjugate
  pairs count as one mode.
- **Spurious eigenvalues** from noise: window length and rank are fixed in the pre-registration. Sensitivity to them
  is exploratory.
- **The dictionary is fixed** before any screen and uses causal inputs only. Dictionaries tuned on outcomes are out
  of scope.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The library MUST estimate a DMD/EDMD operator per bar from a fixed causal dictionary over a rolling
  window (or exponential forgetting). It MUST use constant-time updates, a carried state and ridge regularisation (rank
  truncation optional; at n = 10 not used, per analyze A2). It MUST expose the eigenvalues, the spectral radius, the dominant modulus, period and damping, the
  mode energies and the k-step projection of the return observable.
- **FR-002**: The library MUST pass the recovery, chunked-equals-batch and truncation-causality tests (US1).
- **FR-003**: The visualization MUST provide the plot (US2-1) and the unit-circle page (US2-2), never trading and never
  training a model.
- **FR-004**: Screen (a) MUST compare the Kᵏ projection with a rolling AR / Hankel linear-prediction baseline on the
  same returns and window, per era. A projection lead MUST pass the forecast-split rule (045 stage 3) AND beat the
  baseline's balanced accuracy in every era.
- **FR-004b**: before (a)–(c), a stop rule. EDMD with a fixed dictionary IS a ridge VAR(1) on the lifted
  observables (literature; analyze A1), so the test is whether the non-linear lift adds information. On
  held-out bars per era, the full-dictionary K's one-step R² for the return observable MUST beat the
  returns-only time-delay K (AR(4)) AND zero. If it doesn't, the study reports that the spectra are those of
  a linear AR plus volatility-clustering terms. Screens (b) and (c) still run.
- **FR-005**: Screen (b) MUST use 047's stage-1 rule and controls (the trade's own forward-return bit must pass; a
  random bit must fail). It MUST score the persistence and volatility baselines identically: rolling AR(1), variance ratio,
  atr_pct_roll, 96-bar realised volatility, GARCH(1,1) persistence and the dymi burst. Spectral quantities MUST
  report partial correlation with atr_pct_roll. The priority quantity (literature) is the decay / mode amplitude
  of the squared-return observable. Real-valued spectral summaries only: no sign-of-imaginary-part rules,
  because conjugate pairs make that sign arbitrary.
- **FR-006**: Screen (c) MUST score the source's literal eigenvalue gate and the pre-registered variants with 045's
  stage-3 rule. A candidate gate MUST also beat 049's best baseline gate in 2022.
- **FR-007**: A literature review MUST precede the plan's design decisions. The plan MUST cite it for the dictionary,
  rank, regularisation, window and online-update choices, and for the soundness of the eigenvalue rule.
- **FR-008**: The rules, dictionary, window, rank, regularisation, seeds and controls MUST be committed in a
  pre-registration before any screen statistic is computed.
- **FR-009**: The verdict MUST be INSTRUMENT_FAILED, NO_CANDIDATE or CANDIDATES(list, each labelled SIGNAL, SIZER or
  GATE). It MUST answer the source's claims (projection; eigenvalue regime filter) explicitly. It MUST state why
  Lyapunov/CBF, Neural ODEs and PINNs were not tested.
- **FR-010**: No code under Framework/ and no existing strategy behaviour MAY change.

### Key Entities

- **Dictionary**: an ordered list of causal observables.
- **Operator state**: the windowed sufficient statistics (or forgetting-factor RLS state), rank and ridge, and the last bar.
- **Spectrum per bar**: eigenvalues, modulus, angle, period, damping, energies, condition flag.
- **Projection per bar**: the k-step expected return observable for k ∈ {4, 16, 48}.
- **Screen rows**: projections (a), quantities (b), gates (c).
- **Verdict**: outcome, candidates, and claim answers.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The library passes the recovery, chunked-equals-batch and causality tests on all 10 pairs plus BTC.
- **SC-002**: The full-history run for all 11 pairs completes in under 15 minutes. A one-candle update takes under
  5 ms per pair.
- **SC-003**: The plot for any pair and 14 days renders in under 1 minute, and the unit-circle page in under 2 minutes.
- **SC-004**: Screens (a)–(c) and the verdict complete in under 1 hour, and re-run identically (wall times excepted).
- **SC-005**: The report's first section answers, with numbers:
  - whether Koopman projections beat a linear-prediction baseline;
  - whether any spectral quantity is a sizer or gate lead beyond persistence and volatility;
  - whether the source's eigenvalue rule makes sense and works.

## Assumptions

- **Data and rules:** 045's trade table, 047's statistics and 049's eras, controls, warm-up and baselines are reused
  unchanged. Data are the binance.us 15-minute files and the 037 cache (to 2026-09-06).
- **Dictionary:** a fixed, small, causal dictionary is chosen in the plan from the literature and the source:
  - lagged log returns (a Hankel / time-delay embedding);
  - squared returns;
  - an MA spread;
  - one volume term;
  - selected cross-terms.

  Learned dictionaries (deep Koopman autoencoders) are out of scope (the information-ceiling lesson).
- **Suspension:** the NNNC suspension does not apply (user ruling, 2026-11-10). This is a study of price dynamics and
  the model-free width book, with no NNNC backtest.
- **What a CANDIDATE means:** only a lead for a separately pre-registered backtest.
