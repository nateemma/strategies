# Feature Specification: Kraken exit post-or-take model

**Feature Branch**: `088-exit-post-or-take` (spec folder; work is committed to master)

**Created**: 2026-12-20

**Status**: Draft

**Input**: User description: "Kraken exit post-or-take model: when a custom exit fires (take-profit, unclog, max hold) on the Kraken book HE2+S25+MX, decide at that moment whether to post a maker sell (086 MX: one tick above the close, 15-minute rest, taker fallback) or sell now as a taker, using a small model on information the candles don't have: Kraken signed trade flow (buyer/seller-initiated volume from the trade prints) over the last minutes, plus recent volatility and the post's distance. Why: study 086 maker exits KEPT (16.0 / 3.62 %/yr) but 16 % of posts fall back and sell ~80 bp below the decision close; a perfect-foresight choice would add +1.4 / +3.8 points/yr (829ceb69); 087 showed a shorter wait doesn't help (DROPPED: the drop happens in the first minutes), so the choice must be made when the exit fires. Must: (1) build per-post features from Kraken trade prints without lookahead, verified against the 1-minute bars, with a manifest; labels from the 086 sidecar and the counterfactual bp; (2) a cheap screen first: fit early, test late and vice versa, simple models only, judged on bp saved per custom exit out of sample; stop at the screen if it saves too little; (3) if the screen passes, a pre-registered backtest arm vs MX with the 086/087 instrument checks; (4) if kept, a secondary book in the f16 blind fold — f16 must not be read before 2027-02-15; (5) a live path with a safe default (post, as MX) when the feed is missing or stale — specify it and check parity on recorded data, but don't change the running bot. Out of scope: entries, stops, the signal model, live money, order-book depth. Repo is public: plain words, no personal details."

## Background

The Kraken candidate book is HE2 + S25 with maker exits (MX, study 086). When a custom exit fires, MX posts a sell
one tick above the minute's close and waits up to 15 minutes; if it has not filled, it sells as a taker. 84–86 % of
posts fill (median 1 minute, +1.4 bp); the rest fall back and sell about 80 bp below the close, because the price was
already falling. If every fallback had instead been sold at the close, the book would earn +1.4 (2023–24) and
+3.8 (2025–26) points a year more (descriptive bound, 829ceb69). Study 087 showed that waiting less does not help
(both arms DROPPED): the drop comes in the first minutes. So the choice has to be made at the moment the exit fires,
using information the 1-minute candles do not carry. The candidate information is **who is trading**: Kraken's trade
history labels every trade as buyer- or seller-initiated, so the recent balance of aggressive selling is known at the
decision time.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Screen: is there a usable post-or-take signal? (Priority: P1)

The researcher builds, for every exit post the MX book made, a small set of features from the Kraken trades in the
minutes before the decision (signed volume balance, trade count, recent volatility, the post's distance from the
close), together with what happened (filled or fell back) and what selling at the close would have gained or lost.
Simple models are fitted on one period and tested on the other, and the result is stated as basis points saved per
custom exit and as points per year, against the 829ceb69 bound. If the saving is too small, the work stops here and
the negative result is recorded.

**Why this priority**: it is the cheap gate (constitution VII). Everything else depends on a signal existing, and it
needs no backtests.

**Independent Test**: run the screen from the recorded 086 outputs and the fetched trade windows; it writes a result
file with the out-of-sample saving per period and a PASS / STOP verdict against the pre-registered threshold.

**Acceptance Scenarios**:

1. **Given** the 086 sidecar and trade windows for every post, **When** the screen runs, **Then** every post has a
   feature row built only from trades printed before the decision minute ended, or is listed as missing with a reason.
2. **Given** a model fitted only on earlier posts (2022 for 2023–24; 2022 and 2023–24 for 2025–26), **When** it is
   applied to the later period, **Then** the result reports bp saved per custom exit and points per year in each tested period, the share of
   posts switched to taker, and the share of the bound captured.
3. **Given** a saving below the pre-registered threshold in any tested period, **When** the screen finishes, **Then**
   the verdict is STOP and no backtest arm is built.

---

### User Story 2 - Backtest arm against MX (Priority: P2)

If the screen passes, the chosen model (fixed in advance from the screen, fitted on data before each fold) decides
post or take inside the walk-forward backtest at 1-minute detail. It runs on f00–f14, 2022 and f15, seeds 1 and 2,
pre-registered, with every 086/087 instrument check plus checks that the model saw no future trades and that its
decisions in the backtest match the screen's for the same posts.

**Why this priority**: the screen counts the saving post by post; only a backtest shows the effect on the book
(changed exit times, later entries, sizing).

**Independent Test**: one runner builds the arm, runs it, checks the instrument (no P&L read on failure), and writes
a KEPT / DROPPED verdict against MX.

**Acceptance Scenarios**:

1. **Given** a passed screen, **When** the arm runs, **Then** each fold's model was fitted only on posts that closed
   before that fold's test start, and every decision is logged with its features and probability.
2. **Given** the arm results, **When** the verdict runs, **Then** the arm is KEPT only if it beats MX in both halves
   on both seeds and the 2022 risk goals still hold.

---

### User Story 3 - f16 secondary book (Priority: P3)

If the arm is KEPT, it is added to the f16 blind fold as a further secondary book by an amendment to the f16
pre-registration, written before 2027-02-15 and before any f16 data is read for it.

**Why this priority**: the walk-forward data has now been used for the bound, 087 and the screen; only f16 is fresh.

**Independent Test**: the amendment exists, names the book, its rule against MX and g03, its models (fitted only on
data before f16), and is committed before f16 runs.

**Acceptance Scenarios**:

1. **Given** a KEPT arm, **When** the amendment is written, **Then** it is committed before 2027-02-15 and records
   every number already seen that bears on f16.

---

### User Story 4 - Live path specified and checked for parity (Priority: P3)

The live path is written down: at the exit decision the bot reads Kraken's recent public trades, builds the same
features, and takes or posts; if trades cannot be read or are older than a set limit, it posts (MX behaviour). Parity
is checked by building features for recorded decisions from two independent reads of the same trade history and
comparing them. The running dry-run bot is not changed.

**Why this priority**: a backtest gain that cannot be computed live is worth nothing (the 720-bar warm-up lesson),
but the live change itself waits for a KEPT result.

**Independent Test**: a parity report on recorded windows shows identical features (or differences within a stated
tolerance) and lists the safe-default cases.

**Acceptance Scenarios**:

1. **Given** recorded trade windows, **When** features are built by the backtest path and by the live path code,
   **Then** they match within tolerance on at least 99 % of decisions.
2. **Given** a missing, empty or stale trade read, **When** the live path decides, **Then** it posts (MX) and logs why.

### Edge Cases

- A post whose decision minute has no trades at all on Kraken (thin pairs at night): features are defined
  (zero volume, no balance) and the case is counted; the model must handle it, not drop it.
- Trades with identical timestamps across the decision boundary: a trade belongs to the decision only if it printed
  strictly before the decision minute ended.
- Posts refused by the 1-hour rule (logged but placed no order): only the post that became the order is a decision.
- Posts later replaced by a stop or ROI exit: excluded from labels, counted.
- The same-price fallback case found in 087 (the fallback minute opens at the post price): labelled as a taker exit,
  as in 087 amendment 1.
- Trade windows that cannot be fetched (API errors, gaps): the post is listed as missing; the screen fails its
  instrument check if more than 2 % of posts in any period are missing.
- Seeds share almost all trades: the screen uses seed 1 posts; seed 2 is reported, not counted as replication.

## Requirements *(mandatory)*

### Functional Requirements

**Data**

- **FR-001**: The system MUST obtain, for every MX exit decision (walk-forward f00–f14, 2022, f15), Kraken's
  public trade history (price, volume, time, buyer- or seller-initiated) for a window from at least 30 minutes before
  to 15 minutes after the decision minute ends, without any account or key.
- **FR-002**: The trade windows MUST be checked against the existing Kraken 1-minute bars for the same minutes
  (open, high, low, close equal; volume within 1 %) and the share that agree reported; the screen MUST NOT run if
  fewer than 99 % of checked minutes agree.
- **FR-003**: The data MUST be recorded in a manifest (source, pairs, windows, counts, file hashes, fetch dates) so
  the screen can be re-run on the same inputs.
- **FR-004**: Features for a decision MUST use only trades printed strictly before the end of the decision minute;
  this MUST be tested by rebuilding features with every later trade removed and checking they are unchanged.

**Labels**

- **FR-005**: Each decision MUST carry its MX outcome (maker fill at the post price, or fallback at its fill price,
  read from the 086 sidecar with the 087 amendment-1 rule) and the counterfactual of selling as a taker at the
  decision close, both net of Kraken fees and spread as in 086, so that the saving of "take" over "post" is known in
  basis points and in dollars.

**Screen**

- **FR-006**: The screen MUST fit only simple models (a logistic regression and a shallow tree, at most a handful of
  features) and MUST use time-ordered, expanding splits (constitution XI): fit on 2022, test on 2023–24; fit on 2022
  and 2023–24, test on 2025–26; fit on everything before f15, test on f15 (reported only). 2022 is training data only.
- **FR-007**: The screen MUST judge the decision rule (take when the predicted saving of taking is positive) by
  out-of-sample dollars and bp saved per custom exit, converted to points per year in each tested period, not by
  accuracy or AUC (constitution III); accuracy may be reported.
- **FR-008**: The pass rule MUST be pre-registered before the screen runs: PASS iff the primary model's saving is at
  least 10 % of the 829ceb69 bound in each walk-forward half (≥ 0.14 points/yr on 2023–24, ≥ 0.38 on 2025–26) AND it
  beats both placebos (FR-009) in both halves; otherwise STOP. f15 is reported, not part of the rule.
- **FR-009**: The screen MUST compare against two placebo decision rules: a random rule with the model's take share
  (10 seeds; the model must beat all 10) and the same model form using only candle information (the decision minute's
  return and range, the 5-minute return, post distance, exit reason), and report every rank.
- **FR-010**: A STOP verdict MUST end the feature after recording the result; no arm is built.

**Arm**

- **FR-011**: If the screen passes, the arm MUST be pre-registered before it runs, with the model form and features
  fixed from the screen, refitted for each fold on posts that closed before that fold's test start.
- **FR-012**: The arm MUST pass every 086/087 instrument check against MX plus: no feature uses a trade after its
  decision; backtest decisions agree with the screen's for at least 99 % of the posts both contain; the take share
  is between 1 % and 99 % (the model does something).
- **FR-013**: The arm verdict MUST follow the project rule: KEPT if it beats MX in both halves on both seeds with the
  2022 risk goals met; it MUST report seed means, the cash floor per half, f15, and the share of the bound captured.

**f16 and live**

- **FR-014**: A KEPT arm MUST be added to f16 only by an amendment committed before 2027-02-15; no f16-window trade
  windows may be read for this feature before then except the dry-run comparison data already disclosed in amendment 7.
- **FR-015**: The live decision path MUST be specified (what is read, when, which features, the staleness limit) and
  MUST default to posting when trades cannot be read or are stale; its parity with the backtest features MUST be
  checked on recorded windows.
- **FR-016**: Nothing in this feature may stop, restart or reconfigure the running bots or recorders.

**Reporting**

- **FR-017**: Every result MUST be recorded in the research log and committed with its pre-registration; outputs
  committed to the public repository MUST contain no personal details or home paths.

### Key Entities

- **Decision**: one MX exit post that became an order — pair, trade open time, decision minute, exit reason, close,
  post price, tick, seed, period.
- **Trade window**: Kraken trades around a decision — time, price, volume, side; its fetch record and hash.
- **Feature row**: the decision's features (signed volume balance over the last 1, 5 and 15 minutes, trade count,
  recent 1-minute volatility, post distance in ticks and bp, exit reason) — built only from earlier trades.
- **Label**: post outcome, take counterfactual, saving of take over post (bp and dollars).
- **Screen result**: per split and period — take share, dollars and bp saved, points per year, bound share, placebo
  ranks, PASS / STOP.
- **Arm result**: as 086/087 verdict files, plus per-decision logs.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Trade windows exist for at least 98 % of decisions in every period, and at least 99 % of checked
  minutes match the 1-minute bars.
- **SC-002**: The no-lookahead test shows zero feature changes when later trades are removed.
- **SC-003**: The screen produces a PASS or STOP verdict against the pre-registered threshold, with out-of-sample
  savings reported for every split and period, and both placebo ranks.
- **SC-004**: If the screen passes, the arm produces a KEPT or DROPPED verdict with all instrument checks passing
  (or an amendment explaining a failure before any P&L is read).
- **SC-005**: The live path document and parity report exist, with features matching on at least 99 % of recorded
  decisions and every safe-default case listed.
- **SC-006**: Whatever the outcome, the result and its evidence are in the research log within one working session of
  the verdict, with the same weight for a negative result as for a positive one.

## Assumptions

- Kraken's public trade history (no keys) returns buyer/seller side and can be paged from any past time, as the
  existing forward fetcher already uses; data downloads were approved by the user on 2026-12-18. The existing trade
  files (from 2026-09) drop the side field, so windows are fetched again with it.
- The 086 MX runs (and the 087 amendment-1 rule) are the source of decisions and outcomes; their trades are the same
  across seeds apart from a few, so seed 1 decisions drive the screen.
- A decision is made at the end of the 1-minute candle on which the custom exit fires (the backtest's resolution);
  live, the same decision is made when the exit fires on the live price, which the parity check must state.
- Order-book depth is not available historically for Kraken and is out of scope; the live depth recorder's Kraken
  data may be noted but not used.
- f16 data is not read; the walk-forward periods have already been used for the bound and for 087, which the
  pre-registrations disclose.
- Entries, stops, ROI, the signal model and the fixed wallet basis are unchanged; nothing here trades real money.
