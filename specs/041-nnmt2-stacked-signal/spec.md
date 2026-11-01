# Feature Specification: NNMT2 — Binary Move Heads and a Stacked Signal Head

**Feature Branch**: `041-nnmt2-stacked-signal` (spec directory; work is committed to master)

**Created**: 2026-11-01

**Status**: Draft

**Input**: User description: "use the speckit process to create a variant of NNMTStrategy (e.g. NNMT2Strategy) that uses binary signals for the task heads (all of them), and another head (signal) that takes the path-aware triple barrier labels, and uses the output from the binary heads as inputs, along with the raw + indicator inputs. So, this is essentially a combination of the studies you just ran. It will likely need a new multitask Classifier class and a new classifier factory (or maybe just a new type). Input for the trading head is still gbb_path."

**Design decisions (user, 2026-11-01)**:
- **Binary heads:** the vol-expansion ladder vx8 / vx16 / vx48 / vx96 / vx192.
- **Gradients:** stop-gradient from the signal head into the binary heads.
- **Network shape:** a separate LSTM for every head, with no shared pre-LSTM.
- **First use:** the signal head as the width-book stake sizer.

## Background *(evidence; research results 2026-10-27 to 2026-11-01 and memory)*

- **NNMT today.** NNMT (`NNMT/NNMTStrategy.py`) is the multi-task family. Its selected model
  `NNMT_LR_RI` trains a shared LSTM on NNNC's 24 indicators plus raw8. That trunk feeds six 3-class heads:
  - trading (gbb_path);
  - five auxiliary heads: regime, risk, momentum, flow and profit.

  040 found:
  - the auxiliary heads have skill but don't rank trades;
  - multi-task training gives no benefit;
  - the trading head is not a better sizer than ARO.
- **Stacked combiner screen** (`research/nnmt/screens_stack.json`). A combiner fitted on the 18 head
  probabilities of the heads-trained NNMT (`MT_LR_RI_AH`), targeting the triple-barrier label,
  passed only marginally: gap 0.0596 against ARO's 0.0575, ahead of ARO in 4 of 7 drop-one folds.
  - It mostly used the profit head's "not neutral" side, which is largely volatility.
  - Once ATR is controlled, its partial correlation with trade outcome fell to 0.032 (ARO 0.073).
- **Not-neutral screen and sizer arms** (`research/nnmt/screens_notneutral.json`,
  `research/head_sizer/`).
  - **Profit:** the profit head's "not neutral" probability passed the screen, including beyond ATR.
    As the width-book sizer (`cs_prof`) it scored 60.31 against cs_aro's 59.95 and FAILED: −1.35 pp
    early, +1.71 pp late.
  - **Flow:** flow mixed with ARO (`cs_flmix`) FAILED in both halves.
- **Vol-expansion ladder** (`research/vx_heads/`). vx_H = 1 when the price path's largest
  excursion over the next H bars is at least k_H × the current ATR(14)%. k_H was set on f00's
  training window for a 40% positive rate: 2.97, 4.41, 8.10, 11.77 and 17.14 for H = 8, 16, 48,
  96 and 192.
  - **Stage 0 (realised labels at trade bars):** only vx192 passes. Trades with a big 2-day move
    ahead average 0.025 pp against 0.093 without, and the sign holds in 5 of 8 folds.
  - **Persistence:** a trailing "it moved recently" score recovers the labels only at AUC 0.47–0.53.
  - **Stage 1** (`NNMT_LR_RI_VX`, the vx ladder in NNMT's 3-class heads with an empty class) is
    training now. Its stage-2 trade screen is pending.
- **The bar.** The reference sizer is `cs_aro` (59.95 on 15 folds). The width book `w_aro` scores
  51.44. Every sizer so far (HGB, composite, profit head, flow mix) has either tied cs_aro or trailed
  it in at least one half.
- **What carries over.** Two-pass scoring is required: the tail pass loads the training window and
  the test pass loads the test window alone (`research/head_sizer/signals.py`). Model outputs
  depend on how much history is loaded. On f00, a single pass shifted head probabilities by up to
  0.09 and ARO's p_buy by up to 0.52.

## User Scenarios & Testing *(mandatory)*

The user is the researcher. They want one network that combines the two ideas they have tested
separately:
- heads that only say whether something is about to happen;
- a decision head that reads those answers alongside the raw inputs.

They then want to know whether that decision head sizes width-book trades better than ARO.

### User Story 1 - An NNMT2 model that trains the declared heads, and only those (Priority: P1)

The researcher declares an NNMT2 strategy. On one fold it trains a model with three kinds of head:
- the 3-class trading head, on NNMT's unchanged gbb_path label;
- five 2-class move / no-move heads, on the vx ladder;
- a 3-class signal head, on the path-aware triple-barrier label.

Each head has its own LSTM over the same inputs. The signal head also reads the five binary heads'
move probabilities, and its loss never trains them.

**Why this priority**: Nothing else can be judged until the model provably does what it claims. A
signal head whose loss leaks into the binary heads, or a trading label that changed, would make
every later result uninterpretable.

**Independent Test**: Train NNMT2 on f00 and run the instrument checks below. No backtest is needed.

**Acceptance Scenarios**:

1. **Given** NNMT2 trained on f00, **When** its labels are audited on the training window, **Then**:
   - the trading label is identical, row for row, to NNMT_LR_RI's on the same window;
   - each vx head's label has exactly two classes, equals the vx study's label on every shared bar,
     and has a positive rate within 0.35–0.45 pooled on volume > 0 bars. Amendment 2026-11-01, made
     before any NNMT2 training: the band is judged on k_H's calibration population. The training
     frame also contains gap-filled zero-volume candles (up to 65% of a pair), where the all-bar rate
     is 0.45–0.48;
   - the signal label matches 034's triple-barrier definition, row for row, on the same bars.
     Buy is checked against the 037 cache's `label:tb_buy`, sell against an independent
     recomputation of 034's sell rule, and the last 48 bars (truncated horizon) are excluded.
2. **Given** an NNMT2 model, **When** the signal head's loss alone is back-propagated, **Then** the
   gradient on every binary head's parameters is exactly zero, and on the signal head's own
   parameters it is non-zero. The same holds the other way: a binary head's loss gives zero
   gradient on the other heads.
3. **Given** NNMT2 and every existing NNMT class, **When** their model keys are computed, **Then**
   NNMT2's key differs from all of them. Two NNMT2 classes that differ only in a post-model setting
   share a key. A class with no pinned training window resolves to mainline naming.
4. **Given** a trained NNMT2 model, **When** it predicts, **Then** every head's probabilities are
   written per bar: trading sell/hold/buy, five p(move), and signal sell/hold/buy.

---

### User Story 2 - The signal head as the width-book sizer, judged against cs_aro (Priority: P1)

The signal head's buy probability sizes width-book trades exactly as cs_aro does:
- the same entries;
- 1.333× stake on agree, 0.667× on disagree;
- a 0.5 agree share, with the threshold picked on each fold's validation tail.

The arm runs on all 15 folds under a rule committed before any result.

**Why this priority**: This is the question the user asked. The sizer is where every NNNC/NNMT
model change has been measured, so the result compares directly with cs_aro, cs_prof and the
others.

**Independent Test**: A single arm with records for all 15 folds, an instrument check and one
verdict.

**Acceptance Scenarios**:

1. **Given** the trained NNMT2 weights for all 15 folds, **When** the sizer arm is scored, **Then**:
   - the test-window scores come from a pass over the test window alone, and the tail scores from a
     pass over the training window;
   - the test scores equal NNMT2's committed signal tables (max |difference| ≤ 1e-6; the
     previous head-sizer arms observed 0).
2. **Given** the arm's records, **When** the instrument is checked, **Then** it passes per half before
   any P&L is read: trade set equal to the width book's, 0 entry violations, 0 tag mismatches,
   thresholds loaded at 4 decimals, capital within ±10%, and at most 1% of entries without a score.
3. **Given** a passing instrument, **When** the arm is judged, **Then** it gets PASS (PROVISIONAL),
   FAIL or INCONCLUSIVE:
   - PASS means it beats both cs_aro and w_aro.
   - A half gain under 1 pp against cs_aro makes a PASS INCONCLUSIVE.

---

### User Story 3 - Does the stacking add anything? (Priority: P2)

The researcher sees descriptive evidence on where any signal-head result comes from:
- each binary head's skill against its persistence baseline;
- the signal head's trade ranking against two baselines, both using the same early trades and
  metrics:
  - a stacked logistic combiner over the binary heads' outputs, fitted out-of-fold to the same
    triple-barrier label;
  - ARO.

**Why this priority**: A sizer result alone cannot tell the user whether the binary heads helped.
These diagnostics are cheap and use the signal tables the arm already needs.

**Independent Test**: A descriptive report from the signal tables and the 412 early width-book
trades. No new training.

**Acceptance Scenarios**:

1. **Given** NNMT2's test-window tables, **When** the diagnostics run, **Then** they report, per
   horizon and per half:
   - each vx head's AUC and its persistence baseline's AUC;
   - for each score (signal head, logistic combiner, ARO): gap at the median split, partial
     correlation given width, and partial correlation given width and ATR.
2. **Given** the results, **When** they are reported, **Then** they are labelled descriptive. They
   decide nothing.

---

### User Story 4 - Ablation and seed repeat, only if the sizer earns them (Priority: P3)

Both runs below happen only if the sizer arm is PASS or INCONCLUSIVE on margin:
- **Ablation:** a twin with the signal head's binary-head inputs removed, the same in everything
  else, trained and scored as a sizer. This shows whether the stacked inputs matter.
- **Seed repeat:** a seed-2 repeat of NNMT2.

**Why this priority**: Each costs a full 15-fold training run. Neither is informative if the main
arm fails.

**Independent Test**: The ablation and the seed-2 arm each get a verdict under rules committed
before their records exist.

**Acceptance Scenarios**:

1. **Given** a PASS or margin-INCONCLUSIVE main arm, **When** the ablation runs, **Then** it is
   judged against the main arm. "Stacking helps" requires the main arm ahead in both halves.
2. **Given** a PASS, **When** seed 2 runs, **Then** the claim stands only if every half margin
   against cs_aro is positive on both seeds.

### Edge Cases

- **A horizon's label runs past the end of the loaded window** (the last 192 bars for vx192, the
  last 48 for the triple barrier). Those rows get the no-move / hold class, as NNMT's other targets
  fill their neutral class. They never draw on bars outside the training window.
- **Training-data augmentation is requested.** NNMT2 refuses to train with multi-task GAN
  augmentation on, because those GANs condition on NNMT's six task names and have no embedding for
  the vx or signal heads. With augmentation off (the default), every head's label covers exactly the
  same rows.
- **A binary head collapses on a fold** (it predicts one class everywhere). The fold's instrument
  report says so. The signal head still trains, and the collapse is reported, not hidden.
- **The signal head's inputs are in-sample on training rows.** The binary heads were fitted on
  those same rows, so the signal head may over-trust them. This is the accepted cost of the
  stop-gradient design (user decision). User Story 3's out-of-fold combiner and User Story 4's
  ablation are the checks.
- **Pairs whose candles resume inside a validation tail** (XRP, 2023-07). The tail pass loads the
  whole training window, so these pairs are gap-filled and warmed up as the strategy's own pick
  frames are.
- **NNMT exits that read NNMT's auxiliary heads.** NNMT's model-prediction bailout reads `%profit`
  and `%regime`, and its task filters read regime, profit, momentum and flow. NNMT2 has none of
  those heads, so it writes their neutral classes and forces the task filters off. In NNMT2 the
  bailout therefore never fires. This affects only NNMT2's own trading-head backtest (a by-product
  of training), not the sizer arm, whose exits are cs_aro's.
- **The vx study's stage 2 finds that no vx head ranks trades.** NNMT2 still uses all five heads.
  The user asked for all of them, and the signal head can find value the single-head screen
  cannot. The stage-2 result is cited in the report.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The system MUST provide a new strategy family class NNMT2Strategy, a variant of
  NNMTStrategy. It inherits NNMT's inputs, framework, guards and exits unchanged, and differs only
  in its heads, labels and classifier.
- **FR-002**: The trading head MUST keep NNMT's 3-class trading label (gbb_path through
  `get_trading_classes`), computed exactly as NNMT_LR_RI computes it. This includes its use of
  NNMT's original auxiliary targets during label construction.
- **FR-003**: NNMT2 MUST have five binary heads. Each is 2-class, with class 1 = move: the
  excursion over the next H bars is at least k_H × ATR(14)% at t, for H = 8, 16, 48, 96, 192.
  - The labels come from the shared vx label definition, with the k_H recorded in
    `research/vx_heads/stage0.json`.
  - Each head MUST emit a 2-way softmax. A 3-class head with an empty class is not acceptable.
- **FR-004**: NNMT2 MUST have a signal head with a 3-class sell/hold/buy softmax, trained on 034's
  path-aware triple-barrier label: horizon 48; buy = +2% before −5%; sell = −2% before +5%. Sells
  override buys where both apply, as in 034.
- **FR-005**: Every head MUST have its own recurrent encoder (an LSTM) over the same input sequence,
  with no shared pre-encoder. The signal head's decision layers MUST take its own encoding
  concatenated with the five binary heads' move probabilities.
- **FR-006**: Gradients from the signal head's loss MUST NOT reach any binary head's parameters
  (stop-gradient). Each head's parameters MUST be trained only by its own loss. User Story 1,
  scenario 2, MUST verify this by test.
- **FR-007**: Task weights MUST be declared per head, with defaults trading 1.0, signal 1.0 and
  each binary head 0.25.
  - Weights MUST merge from the parent's declaration, never redefined wholesale.
  - The weights are part of the model key.
- **FR-008**: Checkpointing and early stopping MUST monitor the signal head's validation metric,
  because the signal head is the one used. This is a training control, never an acceptance
  criterion.
- **FR-009**: Class weights and loss parameters per head MUST follow NNMT's existing rules, applied
  over each head's own class count. Every fitted artefact MUST be fitted on the training split
  only, refitted per fold (constitution XI).
- **FR-010**: The new classifier MUST be added as a new classifier type in NNMT's existing
  multi-task MLX factory, following the established pattern (enum member, model subclass, factory
  registration). A multi-task trainer subclass MAY be added for the varying head count, class
  counts and stop-gradient. No parallel framework is allowed (constitution, MLX classifier
  extension). A TensorFlow port is out of scope.
- **FR-011**: The model key MUST include every new label method, head declaration, task weight and
  classifier choice. NNMT2's keys MUST differ from every existing NNMT key, and post-model settings
  MUST stay out of the key. Mainline naming MUST work for an NNMT2 base class with no pinned
  window.
- **FR-012**: Predictions MUST write per-bar probabilities for every head into the signal tables
  used by research, with no other change to the table layout.
- **FR-013**: The sizer arm MUST use cs_aro's design and the head-sizer pipeline: width-book
  entries, ARO's weights for the entries, NNMT2's signal p_buy as the score, 1.333× / 0.667×
  stakes at a 0.5 agree share, and the threshold picked per fold on the validation tail.
  - Scoring MUST use two passes: the tail pass loads the training window; the test pass loads the
    test window alone.
- **FR-014**: The sizer arm's rules MUST be committed before any NNMT2 weights or score exist:
  PASS = judge_one against cs_aro AND w_aro; a half gain under 1 pp against cs_aro = INCONCLUSIVE;
  seed 2 before any claim. Results MUST be labelled PROVISIONAL: one era, the early half seen in
  earlier screens, the late half blind.
- **FR-015**: NNMT2 training MUST NOT start while another trainer is running (one trainer at a
  time). It MUST NOT touch the running bots (pid 2661, the live NNNC bot). Framework/ MUST stay
  strategy-agnostic, and there MUST be no pair-specific code.
- **FR-016**: The diagnostics in User Story 3 MUST run on the 412 early width-book trades with the
  existing screen metrics, and MUST be reported as descriptive.

### Key Entities

- **NNMT2 model**: seven heads (trading, vx8, vx16, vx48, vx96, vx192, signal), each with its own
  encoder. Stop-gradient sits on the binary-head inputs to the signal head. It is identified by its
  model key.
- **Head declaration**: per head, its label source, class count, task weight and inputs (the
  sequence, plus the binary heads' outputs for the signal head only).
- **Signal table (NNMT2)**: per fold, pair and bar: trading probabilities, five p(move), signal
  probabilities, and the guard and width columns already recorded for every family.
- **Sizer arm `cs_nnmt2`**: a cs_aro-design arm whose agree score is NNMT2's signal p_buy, with its
  plan, per-fold thresholds, records, instrument report and verdict.
- **Pre-registration**: the committed rules for User Stories 2 and 4, dated before the records they
  govern.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: On f00, every instrument check in User Story 1 passes:
  - trading label identical to NNMT_LR_RI's on 100% of rows;
  - binary heads 2-class with positive rates within 0.35–0.45;
  - signal-head loss gives exactly zero gradient on binary-head parameters;
  - a distinct model key.
- **SC-002**: All 15 folds have trained NNMT2 weights and signal tables. Test-window scores equal
  the tables within max |difference| ≤ 1e-6.
- **SC-003**: The sizer arm's instrument passes in both halves, and the arm gets exactly one
  pre-registered verdict against cs_aro and w_aro, with per-half gains and paired and risk
  verdicts.
- **SC-004**: The descriptive report covers all five vx heads and three comparison scores (signal
  head, out-of-fold logistic combiner, ARO), per half.
- **SC-005**: The ablation and seed-2 arms run only when User Story 4's condition holds. Each gets
  a pre-registered verdict, or the report states why it did not run.
- **SC-006**: Every result is recorded in the repository and in project memory with its label
  (PROVISIONAL / descriptive), and negative results get the same weight as positive ones.

## Assumptions

- **Inputs.** The inputs are NNMT_LR_RI's: NNNC's 24 indicators plus raw8, at NNMT_LR_RI's sequence
  length, using its existing scalers. The include list does not change, so no scaler regeneration
  is needed.
- **Encoder sizes.** Each per-head LSTM is sized like NNMT_LR_RI's shared LSTM (the LSTM_RAW
  filter rule). Seven of them make the model about 7× the encoder parameters. Training time is
  expected at roughly 3–7× NNMT_LR_RI's per fold, which the study accepts.
- **Task weights have limited effect.** With separate encoders and stop-gradient, every head's
  parameters receive gradient only from its own loss. Under Adam, which is largely invariant to
  per-loss scale, task weights mostly matter through the shared epoch, monitor and stopping
  schedule. The defaults in FR-007 are therefore not tuned.
- **Entropy penalty is inherited.** NNMT_LR_RI's entropy penalty on the trading head (0.5) is
  inherited unchanged. No other head gets one.
- **k_H comes from the vx study.** k_H is reused from the vx study (set on f00's training window,
  before every test window) and applied to every fold unchanged.
- **The ARO entry model is unchanged.** The sizer arm's entries come from the width book on ARO's
  tables, exactly as cs_aro's, so only the agree score differs.
- **Live use is not assessed here.** The live history buffer (about 920 bars) and the warm-up
  sensitivity found on 2026-10-31 would need their own check before any dry run.
- **One era (2023–26) means nothing is adopted.** Adoption is the user's call.
