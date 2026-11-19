# Feature Specification: Forward-label feasibility harness

**Feature Branch**: `develop` (nested strategies repo; no feature branch)

**Created**: 2026-11-19

**Status**: Draft

**Input**: User description: "Forward-label feasibility harness (058): a fast, freqtrade-free test harness that assesses whether a model architecture can learn genuinely forward-looking (non-indicator) labels, decoupled from entry/exit gates, stake sizing and backtest P&L. [...] trains a model directly on per-bar frames built exactly as the strategy builds them [...] scores it with the 057 model-card metrics [...] minutes-per-fold rather than the 70-120 min of run_folds [...] (1) frame/dataset builder [...] (2) a trainer for the MLX classifier architectures at 2-3 capacity sizes plus linear and tree baselines, with a training-recipe diagnosis step whose bar is the LSTM matching the tree's own-label AUC on the multi-horizon-vote label; (3) a reproduction check against an existing run_folds-trained 057 card; (4) a resumable matrix runner over label x input x architecture x size with a capacity / learning-curve readout; (5) a fixed pre-registered screen rule for promoting a cell to backtested arms, nothing adopted by the harness itself. Strategy-agnostic core, documented for external users [...] leak-free [...]". User goal (2026-11-19): "a test harness that can (relatively) quickly assess the feasibility of a model architecture to predict the truly forward looking labels."

## Context

057 gave every model a framework-free card, and the cards changed what we know:

- NNNC backtest P&L is mostly the entry/exit gates and stake sizing; the models themselves tie, or lose to, a linear
  model on the same inputs (14 NNNC cards, one narrow MODEL_PASS: wr_gbr_sz).
- Earlier architecture studies (018, the NNC classifier study) were judged either on the gbb label — an indicator
  rule every architecture reproduces (own-label AUC ~0.97) — or through backtest P&L. Neither says whether a deeper
  or different architecture can learn a **forward-looking** label.
- On a true price-path label the production recipe learns nothing while simpler models do: on the multi-horizon-vote
  label the NNNC LSTM's own-label AUC is .505 / .498 (early / late), a linear model on the same inputs .546 / .542
  and a small gradient-boosted tree .587 / .572. That is a **training failure**, not an information ceiling.
- Training a model through `run_folds` takes 70–120 minutes per model because it trains inside a freqtrade backtest.
  A matrix of labels × inputs × architectures × sizes is weeks of compute that way.

This feature builds the instrument for one question — *can architecture A learn forward label L from inputs I, and
does that skill reach the realised forward return?* — cheaply enough to ask it many times, and without any gate,
exit, sizing or wallet effect in the answer.

Two outcomes are both useful: a label that some architecture learns beyond the tree (a lead for NNNC and for the
NNMT2 signal-head encoder), or skill that stays flat at the tree's level however deep or long-context the model
(evidence that the ceiling is the inputs, so the next lever is new information: order flow, funding, depth).

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Score one architecture on one forward label, fast (Priority: P1)

The researcher names an architecture, a label, an input set and a fold set, and gets back — in minutes, not hours —
a card in the 057 format: own-label skill, skill against the realised forward return, the same-input linear and
tree baselines, top-decile net return, null and positive controls, per era with confidence intervals.

**Why this priority**: this is the instrument. Everything else is repetitions of it.

**Independent Test**: run one cell (LSTM, multi-horizon-vote label, ARO inputs, screening folds) and receive a
complete card whose baseline numbers match the existing 057 lb_mhv card's baselines on the same bars.

**Acceptance Scenarios**:

1. **Given** a declared cell and fold set, **When** the researcher runs it, **Then** a card-compatible report and a
   one-line summary are written, with every era's metrics and confidence intervals present.
2. **Given** a cell whose label cannot be computed on some bars (end of history, missing data), **When** it runs,
   **Then** those bars are excluded from training and scoring and their count is reported.
3. **Given** the same cell and seed run twice, **When** both finish, **Then** the reports are identical.

---

### User Story 2 - Trust: the harness reproduces an existing card (Priority: P1)

Before any harness number is read as a finding, the harness re-trains a model that `run_folds` already trained and
carded (cs_tba: ATR triple-barrier label, ARO inputs, LSTM_RAW), with the production recipe and the production input
scaling, and shows its card agrees with the 057 card within a stated tolerance.

**Why this priority**: a fast instrument that disagrees with the slow one is not an instrument (Constitution IV:
prove the thing is live; memory: audit the instrument before theorising).

**Independent Test**: the reproduction run prints per-era own-label and return AUCs next to the 057 cs_tba card's,
the per-bar prediction agreement, and PASS / FAIL against the pre-declared tolerance.

**Acceptance Scenarios**:

1. **Given** the cs_tba fold plan, **When** the reproduction check runs, **Then** it reports PASS only if every
   per-era AUC is within the tolerance of the 057 card and the bar sets are identical.
2. **Given** a reproduction FAIL, **When** the researcher runs a matrix, **Then** the harness refuses and names the
   failed check.

---

### User Story 3 - Fix the training recipe for forward labels (Priority: P1)

The researcher runs a diagnosis on the multi-horizon-vote label: per-class statistics, prediction spread, training
and validation curves, and a small, declared set of recipe variants (objective, class weighting, learning rate,
early-stop rule, batch composition), one parameter space at a time, until the LSTM's own-label AUC reaches the tree's
on the same bars — or the diagnosis records why it cannot.

**Why this priority**: every deeper architecture inherits the recipe. Comparing architectures with a recipe that
cannot learn a learnable label would make the whole matrix look flat for the wrong reason.

**Independent Test**: a diagnosis report listing each variant, its own-label AUC per era, the tree's, and the
chosen recipe, plus the diagnostics recorded before any variant was tried.

**Acceptance Scenarios**:

1. **Given** the production recipe, **When** diagnosis runs, **Then** per-class and per-epoch diagnostics are
   written before any variant is trained.
2. **Given** a variant reaching the bar, **When** it is adopted as the harness recipe, **Then** the reproduction
   check (Story 2) is unaffected (it always uses the production recipe) and the adopted recipe is recorded in every
   later cell's report.

---

### User Story 4 - The matrix and its capacity readout (Priority: P2)

The researcher declares a matrix of labels × input sets (including window length) × architectures × sizes and runs
it unattended, one cell at a time, resumable after an interruption. The output is a comparison table and a readout
of whether skill rises with model size and with context length, against the tree and linear baselines given the
same window.

**Why this priority**: this answers the user's question ("is a deeper or different architecture better on forward
labels?") once Stories 1–3 make the instrument trustworthy.

**Independent Test**: run a small declared matrix (2 labels × 1 input × 2 architectures × 2 sizes), interrupt it
mid-way, resume, and receive the full table with no cell trained twice.

**Acceptance Scenarios**:

1. **Given** a declared matrix, **When** it runs, **Then** cells already complete with an unchanged definition are
   skipped and each finished cell is written before the next starts.
2. **Given** a finished matrix, **When** the table is generated, **Then** each (label, input) group shows every
   architecture and size next to its linear and tree baselines, and a per-group statement of whether skill increases
   with size and with window length (with confidence intervals).
3. **Given** a label that no model, baseline included, learns above chance on its own target, **When** the table is
   generated, **Then** that label is flagged unlearnable on these inputs rather than ranked.

---

### User Story 5 - Pre-registered promotion to backtested arms (Priority: P2)

A fixed, pre-registered screen rule decides which cells are worth a backtested arm. The harness only flags; it never
adopts, and a cell's learnability never stands in for P&L (Constitution III).

**Why this priority**: the harness exists to decide where to spend slow backtests.

**Independent Test**: the promotion list for a finished matrix is computed by the rule committed before the matrix
was read, and every promoted or rejected cell shows which condition decided it.

**Acceptance Scenarios**:

1. **Given** a finished matrix, **When** promotion is computed, **Then** a cell is promoted only if, in both eras,
   its return-AUC CI lies above 0.5, its return AUC exceeds the same-window linear and tree baselines' (point
   estimates, as the 057-v1 bar), and its top-decile net return is positive. CI-significant beats (difference CI
   above 0) are reported alongside but do not decide.
2. **Given** the rule was committed after the matrix results were first read, **When** promotion is computed,
   **Then** the output is labelled exploratory.

---

### User Story 6 - Plug in a new architecture (Priority: P3)

A user (in this repo or externally) adds an architecture and runs it through the harness without touching its core.

**Why this priority**: the harness should outlive this matrix (feeds the NNMT2 pluggable-encoder work).

**Independent Test**: follow the documentation to register a trivial architecture and obtain its card.

**Acceptance Scenarios**:

1. **Given** the documentation, **When** a user registers an architecture by name, **Then** it is available to cells
   and matrices with no change to the harness core.

### Edge Cases

- A label with very rare positives (risk-adjusted-return label: ~1% of bars): the card reports the positive share
  per fold; a fold with too few positives for an AUC is marked void for that metric, not scored as 0.5.
- A long window (256 bars) that extends before a pair's data start or across a data gap: bars without a complete
  window are excluded, and the excluded count is reported per pair.
- A pair that starts late (XRP from 2023-07): included only on folds where it has data; counts reported.
- A model that collapses to a constant prediction: flagged by training health and scored as no skill, never as a
  crash.
- Memory: a cell whose estimated footprint exceeds the machine's safe budget is refused before training starts.
- A cell definition that changes (recipe, label parameter, window) after it ran: treated as a new cell, never
  silently reusing the old result.
- The blind fold (f15) and anything after it: never used by the harness until the user releases it.

## Requirements *(mandatory)*

### Functional Requirements

**Frames, labels, inputs**

- **FR-001**: The harness MUST build per-bar input frames by the strategy's own indicator and input steps (the 057
  adapter frames), so that the inputs are exactly those a strategy using the same input set would see.
- **FR-002**: Labels MUST be computed by the repo's own label functions (the TrainingSignals label methods), with
  each label's parameters declared in the cell definition. The initial label set: return sign at several horizons,
  ATR triple barrier, multi-horizon vote, risk-adjusted return, optimal signals, future Sharpe, local extrema, and a
  forward-return regression target.
- **FR-003**: Input sets MUST include ARO's 24 indicators, the raw8 price features, and raw8 plus cross-asset inputs;
  window length MUST be a cell parameter covering at least 16, 64 and 256 bars.
- **FR-004**: Every cell MUST also be scored against the realised forward return at the label's horizon (entry at the
  next bar's open), identical to the 057 definition.

**Leakage and splits (Constitution XI)**

- **FR-005**: Walk-forward folds, eras and the purge gap MUST be those of the 057 cards (early f02–f07, late f08–f14;
  training span ending at least the label horizon before the test window). The blind fold and later data MUST NOT
  be used.
- **FR-006**: In the harness's own mode, every fitted transform (input scaling, any learned projection) MUST be
  fitted on the fold's training span only. The reproduction mode MUST instead use the production scaling, so that it
  reproduces the 057 card; reports MUST state which mode was used.
- **FR-007**: A label MUST use only bars after the decision bar and within its declared horizon; the harness MUST
  check this per label on a synthetic series before the label is used in a matrix.

**Training and baselines**

- **FR-008**: The harness MUST train any registered MLX classifier architecture (at least LSTM_RAW, Transformer,
  TCN, Wavenet, MLP, xLSTM) at 2–3 declared capacity sizes per architecture.
- **FR-009**: Linear and gradient-boosted tree baselines MUST be fitted on the same bars, the same label and the same
  input window as the model (windowed inputs given to the baselines in a declared, fixed summary form).
- **FR-010**: Each cell MUST include the 057 card's null control (the model's own test predictions shuffled in whole
  calendar-day blocks within the fold; must score at chance) and its positive control.
- **FR-011**: Training MUST be deterministic for a given seed; a cell MAY declare a second seed, and the table MUST
  show seed spread when present.

**Recipe diagnosis**

- **FR-012**: Before any recipe variant is trained, the diagnosis MUST record per-class label shares, prediction
  spread per class, and training / validation curves for the production recipe on the multi-horizon-vote label.
- **FR-013**: Recipe variants MUST be declared up front and varied one parameter space at a time (Constitution VIII);
  the bar is the LSTM's own-label AUC reaching the same-window tree's in both eras on the screening folds.
- **FR-014**: The recipe the matrix uses MUST be recorded in every cell's report.

**Reproduction gate**

- **FR-015**: The harness MUST reproduce the 057 cs_tba card (production recipe, production scaling, same folds) and
  report per-era AUC differences and per-bar prediction agreement against a tolerance declared before the run.
- **FR-016**: The matrix runner MUST refuse to run while the reproduction check is missing or failed.

**Matrix, outputs, promotion**

- **FR-017**: A matrix MUST be declared in a committed file (labels × inputs × windows × architectures × sizes ×
  seeds × fold set); the runner MUST be resumable, run one cell at a time, and skip any cell whose complete report
  matches the current cell definition.
- **FR-018**: Each cell MUST produce a report readable by the 057 comparison table, plus run time and peak memory.
- **FR-019**: The harness MUST produce a comparison table and a capacity readout per (label, input) group: skill vs
  model size and vs window length, each with confidence intervals, next to the baselines.
- **FR-020**: Promotion to backtested arms MUST use a rule committed before the matrix results are read (return AUC
  CI above 0.5, return AUC above the same-window linear and tree baselines' by point estimate, and positive top-decile
  net return, all in both eras; difference CIs reported, not deciding). The harness MUST NOT adopt anything.
- **FR-021**: A screening fold subset (3 early + 3 late folds) MUST be available for speed, and any promoted cell MUST
  be confirmed on all scorable folds before it is reported as promoted.

**Operation and extension**

- **FR-022**: Only one heavy job (training) MAY run at a time; the runner MUST check for other training processes and
  refuse or wait.
- **FR-023**: A cell whose estimated memory footprint exceeds a declared safe budget MUST be refused before training.
- **FR-024**: The harness core MUST contain no pair- or strategy-specific code; architectures, labels and input sets
  MUST be registered by name.
- **FR-025**: Documentation MUST let an external user register an architecture and run a cell.

### Key Entities

- **Cell**: one (label + parameters, input set + window, architecture + size, recipe, seed, fold set). Identified by
  a hash of its definition.
- **Cell report**: a 057-compatible card for the cell plus run time, peak memory and recipe.
- **Matrix**: a committed declaration of cells; its comparison table and capacity readout.
- **Recipe**: the training settings (objective, class weighting, learning rate, early-stop rule, batch composition,
  epochs) shared by all architectures in a matrix.
- **Reproduction record**: the cs_tba re-training's per-era differences, prediction agreement and PASS / FAIL.
- **Promotion rule**: the pre-registered screen and its per-cell decision.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: One cell on the screening folds (6 folds) at the default size takes at most 30 minutes end to end, and
  the baselines alone at most 5 minutes — versus 70–120 minutes per model through backtest training.
- **SC-002**: The reproduction check passes: the harness's cs_tba card agrees with the 057 cs_tba card within ±0.01
  return AUC and ±0.01 own-label AUC in each era, on an identical set of scored bars.
- **SC-003**: Re-running any cell with the same seed gives a report identical to the 4th decimal on every metric; any
  deviation (e.g. from non-deterministic GPU kernels) is recorded in the cell's summary.
- **SC-004**: The recipe diagnosis ends with either an LSTM whose own-label AUC on the multi-horizon-vote label is
  within 0.01 of the same-window tree's in both eras, or a written diagnosis of why no declared variant gets there.
- **SC-005**: A first matrix of at least 40 cells (≥4 labels × ≥2 input windows × ≥4 architectures + sizes) completes
  unattended within 48 hours of machine time, surviving at least one deliberate interruption with no cell trained
  twice.
- **SC-006**: The comparison table answers, for every (label, input) group, the yes / no question "does any
  architecture beat the tree in both eras?", with confidence intervals.
- **SC-007**: Every label in the matrix passes the synthetic look-ahead check before it is used; any null control
  outside chance voids its cell.
- **SC-008**: A user following only the documentation registers a new architecture and gets its card for one cell.

## Assumptions

- The 057 model-check core (eras, bootstrap, baselines, controls, report format, comparison table) is reused, not
  rebuilt; the harness adds training in place of reading `run_folds` weights.
- The training span, fold boundaries and eras are those of the 057 cards (and of cs_tba's fold plan for the
  reproduction check); the screening subset is f02 / f04 / f06 / f08 / f11 / f14, as in 057 group C.
- The ten walk-forward pairs and the 15-minute timeframe are used; cross-asset inputs are those already built for
  mt2dxa (option 2).
- The harness's own mode fits input scaling per fold (Constitution XI); a difference from production scaling is a
  property of the instrument, disclosed in every report, not a defect.
- A training recipe that works for the LSTM is used for every architecture in a matrix; per-architecture tuning is
  out of scope for the first matrix (it would confound architecture with tuning effort).
- Memory-heavy architectures already measured unsafe at 64 GB (ROCKET, Mamba, TSMamba) are excluded unless a size
  that fits is declared.
- Learnability decides only which cells get a backtested arm; acceptance remains backtest P&L under realistic costs
  (Constitution III). The harness adopts nothing.
- The current 057 queue (groups B / B+ / C) runs to completion before any harness training job starts (one heavy job
  at a time); building and testing the harness's non-training parts may proceed alongside.
