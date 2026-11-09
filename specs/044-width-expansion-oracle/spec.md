# Feature Specification: Width-Expansion Oracle on the gbb Width Book

**Feature Branch**: `044-width-expansion-oracle` (spec directory; work is committed to master)

**Created**: 2026-11-09

**Status**: Draft

**Input**: User description: "Width-expansion oracle on the gbb width book (follow-up to 043, reusing
utils/LeakOracle.py and the research/leak_oracle pipeline). Question: if the gbb width book (NNNC_W_FREE,
NNNC/_width_book.py: entry = gbb rule guard_metric < 0.3 AND bb_width > 0.035 AND bb_width >= the previous
fold's matched width cut) knew whether Bollinger band width will EXPAND over the next N=24 bars (15m),
would that knowledge pay, and if so can a causal forecaster supply enough of it? Leaked signal: the bit
bb_width[t+24] / bb_width[t] > k, used as an extra entry confirmation on width-book candidates; k is
pre-registered (the median of the ratio over the census of width-book candidates, so the perfect bit
passes about half of candidates; no P&L is used to choose it). N=24 is at least the Bollinger window, so
the future width does not share most of its window with the current one; if the band window is longer
than 24 bars, say so and record it. Cheap gate FIRST: run only off (the width book as is) and perfect
(leaked bit) across the 15 walk-forward folds plus 2022 (E0); if perfect does not beat off after costs
(fee + 5 bp/side slippage, net > 0 and net > off) in every era, stop with verdict DONT_BUILD (no ceiling)
and do not run the noise ladder. Only if the gate passes: the 043 noise ladder (flip and magnitude noise,
5 seeds per level, same pass rule), break-even BA per era, and achievable skill on width-book candidates
from causal predictors walk-forward: persistence (current width / recent width trend), a GARCH or
HAR-style volatility forecast, and logistic on the existing indicators; the persistence predictor is the
baseline any other predictor must beat, and its BA is reported as such (a predictor that only matches
persistence adds nothing). Verdict BUILD / DONT_BUILD / INCONCLUSIVE by the 043 rule, pre-registered and
committed before any oracle backtest. Constraints: framework strategy-agnostic (no strategy code under
Framework/; the strategy registers the leaked signal at runtime); oracle modes refuse outside backtest;
off must be byte-identical to NNNC_W_FREE; the width book's own model loads for exit-side columns and must
use existing per-fold weights (no retraining); 043 traps apply (run_folds skips folds with existing
successful arm records; verdict refuses cells with missing windows, e.g. failed backtests during a network
outage). NNNC is suspended until the 036 cost gate opens, so this is a screen, never adoption."

## Background *(evidence; review on 2026-11-09)*

- **043 result.** The same instrument on Ichimoku's leaked Chikou bit (26-bar price direction) found
  break-even BA 0.60–0.68 against achievable ≤ 0.52: DONT_BUILD. Direction at that horizon is close to
  unpredictable (038 agrees). Volatility clusters, so a width-expansion bit should be far more forecastable;
  the open question is whether knowing it pays.
- **The width book.** `NNNC_W_FREE` enters on the gbb rule's eligible bars (guard_metric < 0.3,
  bb_width > 0.035) whose bb_width is at or above a model-free cut: the k-th largest width over the
  previous 90 days' candidates at a fixed share S (`research/train_window/preregistration_width_free.json`).
  It is the bar every NNNC model change must beat (57.37 pp over 15 folds). Its model still loads, for
  exit-side columns only.
- **Band window.** The Bollinger bands behind `bb_width` use a 20-bar window (`utils/DataframePopulator.py`).
  N = 24 > 20, so width at t+24 is computed from bars none of which are in width at t.
- **Related evidence.** On cs_aro's trades, high volatility at entry means better trades (rolling 96-bar
  vol Spearman +0.35/+0.29 with profit); GARCH beats atr_pct_roll as a vol forecast but as gates and
  sizers it was inert or failed (2026-11-07). None of that asked whether *future* width expansion on the
  width book's own candidates is worth anything.
- **2022.** The width book has no 2022 folds. The 2022 NNNC check (`plan_y22aro`, 2026-11-04) has ARO
  weights trained on 2023-01-02..2026-09-07 and tested on the four 2022 quarters. It is DESCRIPTIVE: its
  model saw data after the test era. Here the model only feeds exit-side columns, identically in every arm.

## User Scenarios & Testing *(mandatory)*

The user is the researcher. They want to know, cheaply and before building any forecaster, whether
knowing that volatility is about to expand would make the width book's entries better, and if so whether
any causal forecaster is good enough. The outcome is a go/no-go verdict, never an adopted strategy.

### User Story 1 - The leaked width-expansion bit on the width book (Priority: P1)

The researcher registers the width-expansion bit as the width book's leaked signal and gets an oracle
variant whose `off` mode is exactly the width book and whose `perfect` mode admits only candidates whose
band width will expand by more than k over the next 24 bars.

**Why this priority**: Every later answer is read off this instrument; if it is not exact, nothing is.

**Independent Test**: Backtest the width book and the oracle in `off` mode on the same window and compare
trade lists; start a `perfect` variant outside backtest; backtest `perfect` and check every entry carried
bit 1.

**Acceptance Scenarios**:

1. **Given** the width book and its oracle variant in `off` mode, **When** both are backtested on the same
   fold, **Then** the trade lists are byte-identical and `off` writes no oracle sink.
2. **Given** a `perfect` (or any non-off) variant, **When** it is started in dry-run or live mode, **Then**
   it refuses at startup and the process exits.
3. **Given** a `perfect` backtest, **When** its trades are compared with `off`, **Then** the trade set
   differs and every entered trade was on a candidate whose recorded bit was 1.
4. **Given** the census of width-book candidates in all eras, **When** k is computed, **Then** k is the
   median of bb_width[t+24] / bb_width[t] over those candidates, recorded with the candidate count per era.
   The census arm blocks nothing (its trades equal off's) and its P&L is never read; k is fixed before
   any arm that gates entries.

---

### User Story 2 - The ceiling gate: does perfect knowledge pay? (Priority: P1)

The researcher runs only `off` and `perfect` across all windows and gets a yes/no on whether perfect
knowledge of the bit beats the width book after costs in every era. If not, the study stops with
DONT_BUILD (no ceiling).

**Why this priority**: This is the cheap gate the user asked for: two arms instead of ~70. If perfect
knowledge does not pay, no forecaster can.

**Independent Test**: Run the two arms; read per-era net after costs for both; the gate result follows
mechanically from the pre-registered rule.

**Acceptance Scenarios**:

1. **Given** `off` and `perfect` cells for E0, early and late, **When** the gate is applied, **Then** it
   passes only if `perfect` net > 0 and `perfect` net > `off` net in every era (5 bp/side slippage plus
   the 0.10% fee).
2. **Given** a failed gate, **When** the study is concluded, **Then** the verdict is DONT_BUILD (no
   ceiling), no noise-ladder arm is run, and the report states the per-era gap between perfect and off.

---

### User Story 3 - Break-even skill (Priority: P2, only if the gate passes)

The researcher runs the 043 noise ladder (flip and magnitude noise, 5 seeds per level) and gets the
break-even balanced accuracy B per era under each noise model, magnitude governing.

**Why this priority**: Only meaningful once a ceiling exists.

**Independent Test**: The ladder's cells and the 043 pass rule give B per era and model.

**Acceptance Scenarios**:

1. **Given** the gate passed, **When** the ladder runs, **Then** the 043 instrument checks (perfect BA 1.0,
   perfect ≠ off, flip-0.5 BA within 0.50 ± 0.02, flip-0.5 per-trade day-block CI containing 0) are read
   and reported before any mid-level result.
2. **Given** the ladder's cells, **When** B is computed, **Then** B is the realised BA of the lowest level
   from which every higher level passes (net − off > 0 in ≥ 4/5 seeds and net > 0 in ≥ 4/5 seeds).

---

### User Story 4 - Achievable skill against a persistence baseline (Priority: P2, only if the gate passes)

The researcher gets walk-forward BA on width-book candidates for: persistence (current width relative to
its recent level / recent width trend), a GARCH- or HAR-style volatility forecast, and a logistic on the
existing indicators, plus a null control. Persistence is reported as the baseline.

**Why this priority**: Volatility is persistent, so any predictor scores well above 0.5; only skill
beyond persistence would justify a model.

**Independent Test**: Run the predictors; each reports BA with a day-block 95% CI per era, and each
non-persistence predictor reports its BA difference from persistence with a CI.

**Acceptance Scenarios**:

1. **Given** the predictors, **When** they are fitted, **Then** each fold's fit uses only data before that
   fold's test start, with a purge gap ≥ 24 bars, and the null control (day-block-permuted training labels)
   scores BA within its CI of 0.5 or the achievable result is refused.
2. **Given** the persistence baseline, **When** another predictor is reported, **Then** its difference from
   persistence is shown with a day-block CI.

---

### User Story 5 - Verdict and report (Priority: P2)

The researcher gets a verdict (DONT_BUILD no-ceiling, BUILD, DONT_BUILD, INCONCLUSIVE) by the
pre-registered rule and a report with the gate, the curves (if run), achievable skill, and the gap.

**Acceptance Scenarios**:

1. **Given** any result file with a missing window, **When** the verdict runs, **Then** it refuses.
2. **Given** the rule was committed after any result it reads, **When** the verdict runs, **Then** it
   refuses.

### Edge Cases

- The last 24 bars of any data span have no future width: their bit is undefined, they are not candidates
  for the oracle (recorded as a count), and `perfect` cannot enter there.
- A pair already held: the width book's held-pair rule is unchanged; the bit only removes candidates.
- A fold whose model weights are missing: the fold fails and is never retrained (borrowed-weights rule).
- Backtests that fail at startup (exchange unreachable): run_folds marks the fold failed; cells record the
  missing window and the verdict refuses until they are re-run.
- Re-running after a data or code fix: existing successful arm records are moved aside first, because
  run_folds skips them.
- `perfect` loses to `off`: a legitimate result (the gate fails), not an instrument fault, provided the
  liveness checks pass.
- An era with fewer candidates than the pre-registered minimum: INCONCLUSIVE for that era, stated.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The leaked bit MUST be `bb_width[t+24] / bb_width[t] > k`, with bb_width exactly the width
  book's own column, registered by the strategy at runtime through the existing leak-oracle registration;
  nothing strategy-specific under `Framework/`.
- **FR-002**: The oracle variant's `off` mode MUST produce a trade list byte-identical to `NNNC_W_FREE`
  on the same fold, and write no sink.
- **FR-003**: Every non-off mode MUST refuse outside backtest, at process startup.
- **FR-004**: The oracle MUST only remove width-book candidates (AND with the existing entry); it MUST NOT
  add entries or change exits, stops, stake or the held-pair rule.
- **FR-005**: k MUST be pre-registered as the median ratio over the census of width-book candidates
  (all eras pooled), using no P&L. The procedure MUST be committed before any oracle backtest, and k
  computed from a census arm that blocks nothing, before any arm that gates entries. The census MUST record
  candidates per era and the realised pass share of the perfect bit per era.
- **FR-006**: Eras: E0 = the four 2022 quarters on the existing 2022 ARO weights (descriptive), early =
  f00–f07, late = f08–f14 of the width book's walk-forward plan. The 2022 width cut MUST be the width
  book's latest walk-forward cut (f14's), for all four quarters, as the 2022 cs_aro check did
  (`NNNC_CS_ARO_Y22`), and recorded.
- **FR-007**: No arm may train a model. Every fold MUST use existing weights; a missing model fails the fold.
- **FR-008**: The gate MUST run first with only `off` and `perfect`, and MUST pass only if `perfect` net5
  > 0 and > `off` net5 in every era. On failure, the verdict is DONT_BUILD (no ceiling) and no ladder arm runs.
- **FR-009**: If the gate passes, the noise ladder, instrument checks, break-even rule and governing model
  MUST be the 043 ones (incl. amendment 1's per-trade day-block check), with nominal levels and seeds
  pre-registered.
- **FR-010**: If the gate passes, achievable skill MUST be measured walk-forward on width-book candidates
  for persistence, a GARCH/HAR-style forecast, and a logistic on existing indicators, plus a
  day-block-permuted null control; persistence is the baseline.
- **FR-011**: Verdict rule (pre-registered): DONT_BUILD (no ceiling) if the gate fails; else BUILD if some
  predictor's BA ≥ B (magnitude) in every era, naming it — and a non-persistence predictor counts only if
  it also beats persistence (difference CI lower bound > 0) in every era; DONT_BUILD if every predictor's
  CI upper bound < B in some era; else INCONCLUSIVE. Any era below the minimum candidate count →
  INCONCLUSIVE.
- **FR-012**: The verdict MUST refuse when any cell has a missing window, when the null control failed, or
  when the pre-registration was committed after any result it reads.
- **FR-013**: Net P&L MUST be reported in USDT after the backtest fee and 5 bp/side slippage, with 15 bp/side
  as sensitivity, and in pp (percent of the wallet) per era for comparison with the width-book bar.
- **FR-014**: If the gate passes, a replay arm MUST run the best predictor's real bits through the backtest
  and be compared descriptively with the noise curve at its BA (043 FR-014).
- **FR-015**: The report MUST state that this is a screen under the NNNC suspension, never adoption, and
  that E0 is descriptive.

### Key Entities

- **Leaked signal**: the width-expansion bit, its horizon (24) and threshold k.
- **Arm**: an oracle mode (off, perfect, flip p, magnitude level, replay) with a seed, run on every window.
- **Cell**: one arm × era: trades, net (5/15 bp), per-trade net, max drawdown, realised skill.
- **Census**: the width-book candidates per era with the ratio, the bit and pass share.
- **Gate result**: per-era off/perfect net and the pass/fail.
- **Verdict**: the decision with B, A, persistence BA and the gap per era.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The `off` variant's trade list matches the width book exactly (0 differing trades) on at least
  one full fold.
- **SC-002**: A non-off variant started outside backtest exits at startup in 100% of attempts.
- **SC-003**: The `perfect` arm's trade set differs from `off`, and 100% of its entries were on bit-1
  candidates.
- **SC-004**: The gate answer is available after two judged arms (off, perfect) plus the census arm, whose
  P&L is not read, over 19 windows (15 folds + 4 quarters),
  with every window complete.
- **SC-005**: Zero models are trained by the study (model artefact count unchanged).
- **SC-006**: The final verdict names the gap (perfect − off per era if the gate fails; B − A and A −
  persistence per era otherwise), with the rule commit predating every result.

## Assumptions

- k is chosen on the pooled census, including test eras. The oracle is lookahead by construction, so this
  only fixes the bit's base rate; predictors learn their own base rate from training data.
- The width book's stake, exits and the 24 h grace stack are taken as they are in `NNNC_W_FREE`.
- 2022 uses the existing Y22 ARO weights. They were trained after 2022, which affects only exit-side
  columns, identically in every arm; E0 is descriptive.
- The 043 instrument and rule are reused, not copied: the study imports 043's generic functions and adds
  only what is specific to the width book (plans, census, predictors). 043's results must reproduce.
- Minimum candidates per era: the 043 pre-registered minimum.
- Results are a screen: NNNC is suspended until the 036 cost gate opens.
