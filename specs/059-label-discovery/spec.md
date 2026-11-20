# Feature Specification: Forward-label discovery and value screen

**Feature Branch**: `develop` (nested strategies repo; no feature branch)

**Created**: 2026-11-20

**Status**: Draft

**Input**: User description: "Forward-label discovery and value screen (059): a reusable, freqtrade-free, CPU-only utility that finds forward-looking labels that are both PREDICTABLE from a given input set and VALUABLE to trade, by statistics rather than by guessing, plus a study applying it to every input type the project has used. [...] (1) future-path statistics builder [...] leak-checked by perturbation; (2) label proposal by canonical correlation / reduced-rank regression between input features and the future-path vector [...] and the same after partialling out forward volatility; (3) a pre-registered parametric label grid [...] plus the CCA-proposed labels; (4) achievable-skill screen: a cheap fixed learner (linear and gradient-boosted tree) per label x input set on purged walk-forward folds [...] early era for selection, late era blind for confirmation; (5) required-skill screen: break-even skill per label from a degraded-oracle sweep [...] volatility-type labels valued as a sizer/filter on the width book; (6) the feasibility map [...] pre-registered rule [...] multiple-testing control [...] nothing adopted. Study: apply it to every input type used so far [...] answering per input set: what is predictable (volatility only, or anything orthogonal), whether any of it clears break-even, and where new information moves the ceiling. Strategy-agnostic core [...] light (CPU) so it can run alongside a heavy GPU job, cached and resumable. Leak-free by construction." User framing (2026-11-20): "a useful and re-usable utility, and another fairly large study [...] Include a study of the various input types that we have been using."

## Context

Every label the project has trained on so far was chosen by hand, and the evidence now says the choice matters
more than the model:

- 058's label audit (research/flh/diagnosis/label_audit.md): on the labels that read only future bars, the best
  single present-state input is bb_width (AUC .55–.68 signal vs hold): their learnable part is forward volatility.
  Direction is near chance (ret_sign_h48 best single input .517).
- 057 model cards: every model's AUC against the realised forward return sits at .50–.52; linear ties or beats the
  nets; the 058 stacking check found no gain from other labels' predictions on the same inputs.
- 043 / 044 / 045 / 047: targets that are predictable (bb_width expansion, indicator futures, crossing events) did
  not pay once their value was measured as trades: predictability is not edge (Constitution III).

This feature replaces hand-picking with a two-sided measurement for each candidate label and input set: how much
skill is ACHIEVABLE from the inputs, and how much skill is REQUIRED for the label's trades to pay after costs. A
label is feasible only where achievable meets required, in both eras. The same measurement, run over every input
set the project has used (and the non-price data it holds), shows where the information ceiling is and whether any
input set moves it.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Is anything predictable beyond volatility? (Priority: P1)

The researcher points the utility at one input set (e.g. aro24) and asks which combinations of future-path
statistics are predictable from it, and whether anything remains predictable once forward volatility is taken out.

**Why this priority**: it answers the central question of 057/058 directly ("is direction in these inputs at
all?") and tells every later step which labels are worth screening. It is useful on its own even if nothing else
is built.

**Independent Test**: run the proposal step on aro24 over the screen folds; it reports the leading predictable
combinations with out-of-sample strength and CIs, their make-up, the same after volatility is partialled out, and
each combination's relation to the realised forward return.

**Acceptance Scenarios**:

1. **Given** an input set and the walk-forward folds, **When** the proposal step runs, **Then** it reports the
   leading predictable future-path combinations, each with out-of-sample strength and a 95% day-block bootstrap CI
   per era, fitted on training spans only.
2. **Given** a reported combination, **When** the researcher reads it, **Then** they see which future statistics
   it is made of (the loadings) and its correlation with the realised forward return, with a CI.
3. **Given** the volatility-partialled run, **When** no combination remains above chance in both eras, **Then**
   the report states plainly that nothing beyond volatility is predictable from this input set.
4. **Given** a synthetic dataset with a planted predictable direction signal, **When** the proposal step runs,
   **Then** it recovers the planted combination (positive control); with the signal removed it reports none
   (null control).

---

### User Story 2 - Does a candidate label pay if predicted at the skill we can reach? (Priority: P1)

For each candidate label (from the pre-registered grid or proposed by Story 1), the researcher sees the achievable
skill on each input set next to the skill needed for the label's trades to pay after realistic costs, and a
pre-registered verdict.

**Why this priority**: this is the decision the project keeps failing to make before building; it turns "this
label looks learnable" into "this label is worth a harness cell". Together with Story 1 it is the MVP.

**Independent Test**: for one label on one input set, the utility reports achievable skill (linear and tree, both
eras, CIs), the break-even skill from a degraded-oracle sweep, and the verdict under the pre-registered rule.

**Acceptance Scenarios**:

1. **Given** a label and an input set, **When** the achievable-skill screen runs, **Then** it reports own-label
   and return skill for a linear model and a gradient-boosted tree on purged walk-forward folds, per era, with CIs.
2. **Given** a direction-type label, **When** the required-skill screen runs, **Then** it reports the skill at
   which the label's trades (as entries, with the project's cost assumptions) stop paying, by injecting errors into
   perfect future knowledge.
3. **Given** a volatility-type label, **When** the required-skill screen runs, **Then** it values the label as a
   sizer or filter on the existing width book rather than as an entry signal, and reports the break-even skill on
   that use.
4. **Given** achievable and required skill, **When** the verdict is computed, **Then** it follows the
   pre-registered rule (achievable lower CI at or above break-even in the early era, then confirmed on the blind
   late era, after multiple-testing control over the grid) and nothing is adopted.

---

### User Story 3 - Where is the ceiling across all our input types? (Priority: P2)

The researcher runs the full grid over every input set the project has used and the non-price data it holds, and
gets a feasibility map: per input set, what is predictable (volatility only, or anything orthogonal), whether any
label clears break-even, and which input sets move the ceiling relative to price-only inputs.

**Why this priority**: it is the study the user asked for; it decides whether the next lever is a different label,
a different input set, or new information, and it feeds the 058 cross-source stacking idea (stack only input sets
that show skill).

**Independent Test**: the study report lists every registered input set with its coverage dates, its proposal
results, its best labels with verdicts, and a comparison against the price-only baseline on the same bars.

**Acceptance Scenarios**:

1. **Given** the registered input sets, **When** the study runs, **Then** every set is screened on the same folds
   and eras, and each set's report states its date coverage and the folds it could not cover.
2. **Given** an input set with shorter history (e.g. order-book depth from 2023), **When** it is compared with
   price-only inputs, **Then** the comparison uses only the bars both cover.
3. **Given** the completed study, **When** the researcher reads the summary, **Then** it names, per input set,
   whether anything orthogonal to volatility is predictable, the feasible labels if any, and the paired difference
   in achievable skill versus price-only inputs with CIs.

---

### User Story 4 - Reuse on a new input set or label family (Priority: P3)

A future study registers a new input set (e.g. new funding data) or a new label family and reruns the utility
without changing its core, getting the same report format.

**Why this priority**: the user wants a reusable utility; future new-information studies should start here instead
of hand-picking labels.

**Independent Test**: register a toy input set and a toy label family from outside the core, run the utility, and
get a complete report without editing core code.

**Acceptance Scenarios**:

1. **Given** a newly registered input set, **When** the utility runs on it, **Then** it is causality-checked before
   use and refused if any value depends on a later bar.
2. **Given** a newly registered label, **When** the utility runs on it, **Then** it is checked to read only bars
   after the current one (perturbation check) and refused otherwise.
3. **Given** documentation, **When** an outside user follows it, **Then** they can register an input set and a
   label and run the screen end to end.

### Edge Cases

- An input set does not cover a fold (history starts later, or the source has gaps): the fold is reported as not
  covered for that set; it is never silently filled or scored on partial data without saying so.
- A future statistic cannot be computed near the end of the data (fewer than H future bars): the bar is unknown
  for that statistic and excluded, never padded.
- A pair is relisted or has a data gap inside a fold (e.g. XRP 2023-07): bars inside the gap are not scored, and
  future-path statistics never span the gap.
- A cross-sectional statistic on a bar where only some pairs have data: computed over the pairs present, with the
  count recorded; bars with too few pairs are excluded.
- The proposal step finds a combination dominated by a single future statistic that is just volatility in another
  form (e.g. range): partialling out uses a volatility block broad enough to remove it, and the report shows what
  was partialled.
- A label is predictable but has too few positive events to value (break-even undefined): reported as
  "insufficient events", never as feasible.
- The degraded-oracle sweep never reaches break-even (even perfect knowledge does not pay): reported as "no
  ceiling", as 044 did.
- Multiple testing: the grid has many labels × input sets; an apparent winner that does not survive the
  pre-registered correction is reported as such.
- Two input sets with very different column counts: achievable skill is compared with the same learners and
  regularisation, and the report notes the column count so capacity differences are visible.

## Requirements *(mandatory)*

### Functional Requirements

**Future-path statistics**

- **FR-001**: The utility MUST build, per pair and bar, a vector of statistics of the bars AFTER that bar only:
  log returns at a declared set of horizons (default 1, 2, 4, 8, 16, 32, 48, 96 bars), maximum favourable and
  adverse excursion, realised volatility and high–low range over each declared horizon, first-touch outcome of
  declared volatility-scaled barriers, and cross-sectional rank and market-relative volatility-scaled return.
- **FR-002**: Every future-path statistic MUST pass a perturbation check: changing any bar at or before t (other
  than close[t] as the reference price) MUST NOT change the statistic at t; failing statistics are refused.
- **FR-003**: Future-path statistics MUST NOT span a data gap or relisting; a bar whose horizon crosses a gap is
  unknown for that statistic.

**Input sets**

- **FR-004**: Input sets MUST be registered (name, source, columns, coverage), never hard-coded in the core; the
  core MUST contain no pair-specific or strategy-specific code.
- **FR-005**: Every input set MUST pass a causality check before use (perturbing bar k changes no input value at
  any bar before k); failing sets are refused.
- **FR-006**: The study MUST register at least: aro24 indicators; raw8 price features at a short and a long trailing
  window; raw8 plus cross-asset columns (raw8_xa); both32; the NNPredict raw16 inputs; the 035 new-input sets
  (MS_VR, MS_BV, OF_TRG); the 045 indicator library; the 049 state-space filter outputs and 050 DMD outputs; and the
  non-price data the project holds with history (051 funding / positioning / sentiment / liquidity / macro tables,
  053 order-book depth 2023–26). An input set that cannot be built causally from the data held is reported as
  excluded with the reason.
- **FR-007**: Inputs for a bar MUST combine the current bar's values with a declared summary of a trailing window
  (so window-length information is available to linear and tree learners without a sequence model).

**Label proposal (Story 1)**

- **FR-008**: The utility MUST estimate the leading predictable combinations of future-path statistics from an
  input set by canonical correlation or reduced-rank regression, fitted on each fold's training span only and
  evaluated out of sample on the test span.
- **FR-009**: For each leading combination it MUST report: out-of-sample strength per era with a 95% day-block
  bootstrap CI, the loadings on future statistics, and the correlation with the realised forward return with a CI.
- **FR-010**: The utility MUST repeat the proposal after partialling out a declared forward-volatility block from
  the future-path statistics, and report whether any combination remains above chance in both eras.
- **FR-011**: The proposal step MUST include a positive control (synthetic planted predictable combination that it
  must recover) and a null control (shuffled-in-time future statistics that must come out at chance).

**Label grid**

- **FR-012**: The candidate labels MUST be declared in a committed pre-registration before any result is read: a
  parametric grid over horizon, threshold, volatility scaling, absolute vs market-relative vs cross-sectional rank,
  and unconditional vs state-conditional (declared states, e.g. low bb_width, after a volatility burst), plus the
  labels proposed by FR-008 (whose construction rule, not their identity, is pre-registered).

**Achievable skill (Story 2)**

- **FR-013**: For each label × input set the utility MUST fit a linear model and a gradient-boosted tree (the 057
  tree baseline settings) on purged walk-forward folds (the 058 screen subset of the plan_cs_tba folds, f02 / f04 / f06
  early and f08 / f11 / f14 late, and its eras; training spans purged
  by the label horizon; scalers fitted on training spans only per Constitution XI) and report own-label skill
  (AUC for classes, R² or rank correlation for continuous labels) and return skill (AUC vs the realised forward
  return), per era, with 95% day-block bootstrap CIs.
- **FR-014**: Selection MUST use the early era only; the late era MUST remain unread until the early-era selection
  is committed, then be read once as confirmation.

**Required skill (Story 2)**

- **FR-015**: For each label the utility MUST estimate break-even skill by a degraded-oracle sweep: perfect future
  knowledge of the label with errors injected at increasing rates, valued after the project's cost assumptions,
  reporting the skill at which value crosses zero, with a CI.
- **FR-016**: Valuation is long-only (spot): the scored class of a direction label is BUY vs rest (sell bars count
  as not-buy) for both achievable and required skill. Direction-type labels MUST be valued as entry signals with
  declared exits on absolute net return (market-relative and cross-sectional labels also report their own
  market-relative return beside it); volatility-type labels
  MUST be valued as a sizer or filter on the existing width book; the valuation used is recorded per label.
- **FR-017**: A label whose perfect-knowledge value is not positive MUST be reported as "no ceiling"; a label with
  too few events MUST be reported as "insufficient events".

**Feasibility map and study (Stories 2–3)**

- **FR-018**: The verdict per label × input set MUST follow a committed pre-registered rule: feasible iff
  achievable skill's lower CI is at or above break-even in the early era after multiple-testing control over the
  full grid, and the late era confirms it (achievable point estimate at or above break-even AND the learner's own
  realised value, top-decile net or filter value, above zero). Nothing is adopted;
  feasible labels become candidates for 058 harness cells or backtested arms.
- **FR-019**: The study MUST report, per input set: date coverage and uncovered folds; whether anything orthogonal
  to volatility is predictable (FR-010); its feasible labels if any; and the paired difference in achievable skill
  against price-only inputs on the bars both cover, with CIs.
- **FR-020**: The utility MUST produce one ranked feasibility table across the full grid and a written summary that
  names the next lever (a label, an input set, or new information) with the evidence behind it.

**Operation**

- **FR-021**: The utility MUST run on CPU only and be light enough to run alongside one GPU training job (it is
  the declared light companion to the one-heavy-job rule); it MUST NOT run alongside another CPU study.
- **FR-022**: Built statistics, inputs and per-cell results MUST be cached by content and the study MUST be
  resumable: rerunning skips completed cells and recomputes only what changed.
- **FR-023**: The utility MUST be documented for reuse (registering an input set, registering a label family,
  running a screen, reading the report).

### Key Entities

- **Future-path statistic**: a named quantity computed from the bars after t only (horizon, kind), with its
  perturbation-check result.
- **Input set**: a registered, causality-checked set of input columns with source, coverage and trailing-window
  summary declaration.
- **Proposed combination**: a weighted combination of future-path statistics found predictable from an input set,
  with loadings, out-of-sample strength per era and relation to realised return; raw or volatility-partialled.
- **Label**: a declared rule turning future-path statistics (and, if state-conditional, a declared present-state
  condition) into a target; its type (direction or volatility) and valuation use.
- **Cell**: one label × input set; holds achievable skill (two learners, two eras, CIs), break-even skill and the
  verdict.
- **Pre-registration**: the committed grid, controls, eras, multiple-testing method and verdict rule, fixed before
  any result is read.
- **Feasibility map**: the ranked table of cells plus the per-input-set summary.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: For aro24, the researcher gets a definite answer to "is anything predictable beyond volatility?"
  (yes with CIs above chance in both eras, or no), from one command, within 2 hours on CPU.
- **SC-002**: The positive control is recovered (planted combination found with CI above chance in both eras) and
  the null control comes out at chance, before any real result is read.
- **SC-003**: Every future-path statistic and every registered input set has a recorded leak check; zero
  statistics or input sets are used without passing.
- **SC-004**: At least 10 input sets are screened in the study, each with coverage stated, or reported as excluded
  with a reason.
- **SC-005**: Every label × input set cell in the pre-registered grid has a verdict (feasible, not feasible, no
  ceiling, insufficient events, or not covered); none is left blank.
- **SC-006**: The full study completes within 3 days of CPU time while a GPU job runs, without slowing that job by
  more than 10%.
- **SC-007**: A new input set or label family can be registered and screened without editing the utility's core.
- **SC-008**: The final summary names the next lever with its evidence, and the user can decide the next study from
  it without further analysis.

## Assumptions

- Price data, fold plan (plan_cs_tba), eras and cost assumptions are those used by 057 and 058; the 057 statistics
  (day-block bootstrap, paired differences, decile tables) are reused.
- The degraded-oracle method and its tooling from 043 are reused for break-even skill; the width book (w_free) is
  the book for valuing volatility-type labels, as in 044 and 056.
- Linear and gradient-boosted tree learners are enough to measure achievable skill for a screen: 057/058 show nets
  have not beaten them on these inputs; a feasible label is then handed to the 058 harness for architecture tests.
- Non-price sources are used only where the project already holds causal history; downloading new data is out of
  scope (a source without held history is reported as excluded).
- The utility runs on the same machine as GPU training and must stay light; CPU-only, bounded memory.
- Nothing is adopted by this feature; any candidate it surfaces still goes through backtested arms (Constitution
  III, V and the experiment workflow gates).
