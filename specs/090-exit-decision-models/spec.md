# Feature Specification: Kraken exit-decision models (take-profit, time exits, the 24-hour cut)

**Feature Branch**: `090-exit-decision-models` (spec folder; work is committed to master)

**Created**: 2026-12-21

**Status**: Draft

**Input**: User description: "Kraken exit-decision models (study 090, from 089's bounds): on the Kraken book HE2+S25+MX, three small per-trade models, one per exit decision, each choosing 'exit as the rule says' vs 'hold' at the moment the rule first fires: (TP) take-profit fires (net > 2.2 %) -> hold = take-profit off for the rest of that trade; (TIME) unclog_12h / unclog_1d first fires -> hold = both suppressed for that trade (max hold 10 days still applies); (CUT) the post-grace -5 % cut fires -> hold = keep the -27 % backstop for that trade. Why: 089 found pair-consistent perfect-foresight bounds of TP +10.3 / +13.8, TIME +6.0 / +7.2, CUT +7.3 / +5.7 points/yr, all above the 1.0 spec bar; holding was better on 65 / 79 / 64 % of decisions. These are ceilings; 088 caught 30 % of its bound late and none early because a model fitted on one regime took far too often in the next. Must: (1) labels from 089's matched trades, pair-consistent, no new backtests for labels; features known at the decision minute only, with a truncation no-lookahead test; (2) a cheap screen first per decision point: simple models only, forward-only fits (2022 -> 2023-24; 2022-24 -> 2025-26), judged on points/yr vs the rule in both test halves; placebos: random hold at the same share (10 seeds) and a trade-state-only / candle-only model; PASS per point = both halves positive and beating >= 6/10 random; (3) for any point that passes, a pre-registered backtest arm on the MX class vs MX, both seeds, both halves, 2022 risk goals, f15, with the 086/089 instrument checks; tiers KEPT / KEPT_STRONG / DROPPED; (4) if kept, a secondary book in the f16 blind fold by amendment; f16 not read before 2027-02-15; (5) a live-path note and parity check on recorded data; never change the running dry-run bot. Out of scope: entries, the signal model, stake sizing, changing the rules' thresholds globally, live money. Repo is public: plain words, no personal details."

## Background

The Kraken candidate book is HE2 + S25 with maker exits (MX, study 086): 16.0 %/yr in 2023–24 (early, folds f00–f07)
and 3.6 %/yr in 2025–26 (late, f08–f14), seed means at a fixed 10k wallet. Its exits are fixed rules. Three of them
decide most trades: **take-profit** (sell once net profit passes 2.2 %; 715 of 1,214 walk-forward trades), the **time
exits** (sell a trade that is still open after 12 hours, or after 24 hours if it is not losing; 320), and the **cut**
(after the first 24 hours the −27 % backstop is replaced by a −5 % stop; 111).

Study 089 asked, for each rule, how much a chooser that knew the future could add by deciding trade by trade between
"exit as the rule says" and "hold". It ran one backtest per rule with that rule switched off and matched every trade
to the book. Holding was the better choice on 65 % (take-profit), 79 % (time exits) and 64 % (cut) of decisions, and
the ceilings are large: +10.3 / +13.8, +6.0 / +7.2 and +7.3 / +5.7 points a year (early / late). These are
ceilings, not expected gains. Study 088 (sell now vs post at an exit) had a ceiling of +1.4 / +3.8; its model caught
30 % of it in the late half and nothing in the early half, because a model fitted on 2022's bear market chose
"take" far too often in 2023–24. **The main risk here is the same: how often holding pays changes from one market
period to the next.** This feature therefore starts with a cheap screen that only ever fits on earlier data and
tests on later data, and builds a backtest only for a decision point that passes it.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Screen: can a simple model choose hold vs exit better than the rule? (Priority: P1)

For every trade where one of the three rules fired in the 089 runs, the researcher has what happened both ways (the
book's exit and the matched trade from the rule-off run) and builds a small set of facts known at that minute: the
trade's state (profit now, age, best profit so far, fall from that best, which rule fired, crash flag), the market's
state (BTC above or below its 200-day average, the pair's and BTC's recent 1-minute moves and ranges). For each
decision point separately, simple models are fitted on earlier periods only and tested on later periods, and the
result is stated as points per year gained over the rule, beside random "hold" choices made at the same rate and
beside models that see only the trade's state or only the candles. Each decision point gets PASS or STOP.

**Why this priority**: it is the cheap gate (constitution VII). It needs no new backtests: labels come from 089's runs.
A decision point that fails here costs nothing more.

**Independent Test**: run the screen from the committed 089 outputs and the existing 1-minute data; it writes one
result file with, per decision point and per test period, points per year gained, hold share, placebo ranks and the
PASS / STOP verdict.

**Acceptance Scenarios**:

1. **Given** 089's base and rule-off trades, **When** labels are built, **Then** every decision trade has a hold value,
   an exit value and the base trades on the same pair that holding would have blocked, or is listed as unmatched with
   a reason; label totals reproduce 089's pair-consistent bound for each period and seed.
2. **Given** a feature row for a decision at minute *t*, **When** all data after *t* is deleted and the row is rebuilt,
   **Then** the row is identical (truncation test), for every feature and every decision.
3. **Given** a model fitted only on decisions whose outcomes were fully known at least 10 days (the longest
   possible hold) before a test fold begins, **When** it is applied to that fold, **Then** the result reports points
   per year gained over the rule, the hold share against the training period's hold share, and the share of the 089
   ceiling captured.
4. **Given** a decision point whose gain is not positive in both test periods, or that does not beat at least 6 of
   10 random-hold placebos in both test periods, **When** the screen finishes, **Then** that point's verdict is STOP
   and no backtest is built for it.

---

### User Story 2 - Backtest arm against MX (Priority: P2)

For each decision point that passed the screen, the model chosen in advance from the screen (fitted per period on
earlier data only, frozen) makes the hold / exit choice inside the walk-forward backtest at 1-minute detail. Each
passing point runs alone; if two or more pass, their combination also runs. Each run covers f00–f14, 2022 and f15,
seeds 1 and 2, is pre-registered, and is compared with MX and with random-hold placebos at the same hold share.

**Why this priority**: the screen counts gains decision by decision; only a backtest shows the effect on the whole
book: longer holds block later entries, held trades can meet the −27 % backstop, and the three rules interact.

**Independent Test**: run the arm's runner; it writes an instrument file and, only if the instrument passes, a
verdict file with both halves, 2022, f15, the placebo ranks and the tier.

**Acceptance Scenarios**:

1. **Given** the arm and MX on the same folds, **When** the instrument check runs, **Then** it confirms: the model
   key is unchanged; every fold ran with the right data; no zero-trade fold; the switch acted (every hold the model
   chose was kept, every exit it chose went out as in MX); the backtest's choices equal the screen model's on the same
   decisions (≥ 99 %); missing entries are explained by same-pair holds (089 amendment 1); MX exit mechanics are
   intact. Any failure → INCONCLUSIVE and no P&L is read.
2. **Given** a passing instrument, **When** the verdict runs, **Then** it reports %/yr in both halves at the fixed
   10k wallet, 2022 return and drawdown against the risk goals (2022 ≥ −15 %, drawdown ≤ 25 %), f15, the cash floor
   (T-bill + 3 points) per half, the placebo ranks and the tier: KEPT (beats MX in both halves, meets the 2022 risk
   goals, beats ≥ 6/10 placebos in at least one half), KEPT_STRONG (KEPT and beats all 10 in both halves) or DROPPED.

---

### User Story 3 - f16 blind fold and live path (Priority: P3)

If an arm is KEPT, it joins the f16 blind fold (test period 2026-12-07..2027-02-14) as a secondary book by an
amendment to the f16 pre-registration, written before f16 is read. A short note states how the dry-run bot would
compute the same facts from its own candles and trade records, and a parity check on recorded data shows the live
computation gives the same choices as the backtest. The running dry-run bot is not changed.

**Why this priority**: f16 is the only fresh-data confirmation; the live path matters only for a kept arm.

**Independent Test**: the amendment is committed with a date before 2027-02-15; the parity check writes a file with
the share of matching choices on recorded decisions.

**Acceptance Scenarios**:

1. **Given** a KEPT arm, **When** the amendment is written, **Then** it is committed before 2027-02-15 and names the
   frozen model files by hash.
2. **Given** recorded pre-f16 decisions, **When** the live computation is run on them, **Then** at least 99 % of
   choices match the backtest's; differences are listed.

---

### Edge Cases

- A decision trade has no match in the rule-off run (its entry was blocked there by an earlier longer hold on the same
  pair): it is excluded from fitting and testing, counted, and the excluded share is reported per period.
- Holding one trade blocks a later same-pair trade that is itself a decision trade: decisions are processed in time
  order per pair; a blocked trade is not offered to the model and its base value counts against holding (089
  amendment 1).
- A trade fires a rule more than once (the 12-hour and then the 24-hour time exit): only the first firing is a
  decision; "hold" suppresses both, as in 089.
- A held trade later meets a different exit (the −27 % backstop, max hold, ROI): that outcome is the hold value, as in
  the rule-off run.
- Training data with very few decisions (2022 has 48 cut decisions per seed): a model is fitted only when its training
  set has at least 30 decisions of each outcome; otherwise that fold follows the rule (no hold; gain 0) and the count
  is reported. Expanding fits (FR-005) make this rare after the first folds.
- Hold share moves between training and test (088's failure): reported for every test period; not a rule, but shown
  beside the result.
- Seeds 1 and 2 share most decisions: fitting uses seed 1; seed 2 is a check, not a second sample.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Labels MUST come from the committed 089 runs only: for each base decision trade, the exit value (book's
  net), the hold value (matched rule-off trade's net) and the base nets of same-pair trades that would be blocked by
  holding. No new backtest is run to build labels.
- **FR-002**: Label totals MUST reproduce 089's pair-consistent bound per decision point, period and seed (within
  0.01 point/yr) before any model is fitted.
- **FR-003**: Every feature MUST be known at the close of the decision minute: trade state (net profit now, age, best
  net profit so far, fall from that best, which rule fired, crash flag, BTC above or below its 200-day average) and
  1-minute candle facts for the pair and BTC (recent returns and ranges over a few minutes to a few hours). A
  truncation test MUST rebuild a sample of rows with all later data removed and get identical values.
- **FR-004**: The feature list, model types (logistic regression; a tree of depth 2 or 3), their settings, and the
  decision threshold rule MUST be fixed in a pre-registration committed before the screen runs. No feature or setting
  is chosen by looking at test results.
- **FR-005**: Fits MUST be forward-only and expanding, per decision point and per test fold: the model for fold
  f_k is fitted on every decision (2022 and walk-forward folds before f_k) whose outcome is fully known — the decision,
  its held path and any blocked trades all closed — at least 10 days (the longest hold) before f_k's test start. f00's
  model therefore uses 2022 only; f08's uses 2022 and 2023–24; f15's uses everything before it. Early = f00–f07,
  late = f08–f14. Scalers and anything else fitted MUST be fitted on the training decisions only (constitution XI).
- **FR-006**: The screen's measure MUST be points per year gained over the rule in each test period, on the 086
  readout basis (fixed 10k wallet), with pair-consistent accounting. Accuracy or other classification scores are
  reported only.
- **FR-007**: Each decision point MUST be compared with (a) 10 random-hold placebos (deterministic seeds) holding the
  same share of decisions as the model in that period and (b) the same model type fitted on trade-state facts only and
  on candle facts only. Placebo ranks and both restricted models' gains are reported.
- **FR-008**: The PASS / STOP rule per decision point MUST be: PASS iff the gain is positive in BOTH test periods AND
  beats at least 6 of 10 random placebos in BOTH test periods; otherwise STOP. The result per point, its share of the
  089 ceiling, and its hold share vs the training hold share MUST be reported whatever the verdict.
- **FR-009**: For each PASS point, a backtest arm MUST be pre-registered before it runs: a switch on the MX book that
  reads the frozen per-period model; runs on f00–f14, 2022 and f15, seeds 1 and 2; 10 random-hold placebos at the
  arm's hold share per period; if more than one point passes, the combination runs as well as each alone.
- **FR-010**: The arm's instrument check MUST pass before any P&L is read (User Story 2, scenario 1); a failure is
  diagnosed from trade keys only and fixed by an amendment written before any P&L is read.
- **FR-011**: The arm's verdict MUST report both halves (%/yr, fixed 10k wallet), 2022 against the risk goals, f15, the
  cash floor per half, placebo ranks and the tier (KEPT / KEPT_STRONG / DROPPED) as defined in User Story 2.
- **FR-012**: A KEPT arm MAY join f16 only by an amendment to `research/kraken_hold/preregistration.json` committed
  before 2027-02-15. No f16 data is read before then.
- **FR-013**: For a KEPT arm, a live-path note and a parity check on recorded pre-f16 data MUST show the bot's own
  candles and trade records give the same facts and choices (≥ 99 % of choices). The running dry-run bot and data
  recorders MUST NOT be stopped, restarted or reconfigured.
- **FR-014**: All runs MUST be CPU-only beside other jobs and never overlap a GPU trainer. Outputs, pre-registrations,
  amendments and verdicts are committed in this repository in plain words with no personal details.

### Key Entities

- **Decision**: one firing of a rule (take-profit, time exit, cut) on a base trade: decision point, fold, pair, open
  time, decision minute, seed; exit value, hold value, blocked same-pair trades and their values; label = hold value −
  (exit value + blocked values).
- **Feature row**: the facts of a decision known at its minute (FR-003), with a truncation-test flag.
- **Screen model**: per decision point and training span: type, settings, fitted values, training span and hold share;
  frozen by file hash when an arm uses it.
- **Screen result**: per decision point and test period: gain (points/yr), hold share, placebo gains and rank,
  restricted-model gains, share of ceiling, verdict.
- **Arm**: an MX book with one or more decision switches reading frozen models; its instrument file and verdict file.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Labels for all three decision points reproduce 089's pair-consistent bound within 0.01 point/yr in every
  period and seed.
- **SC-002**: The truncation test finds 0 differing values on every decision (the cut point has fewer than 200 in
  all, so every decision is tested rather than a sample).
- **SC-003**: Each decision point ends the screen with a written PASS or STOP verdict, both test periods reported, in
  one result file; the screen needs no new backtests.
- **SC-004**: No model used for a test period was fitted on any decision closing less than 10 days before that period
  starts, or later (checked and recorded in the result file).
- **SC-005**: For any arm, the instrument passes before P&L is read, and the verdict file states both halves, 2022 vs
  the risk goals, f15, the placebo rank and the tier.
- **SC-006**: If an arm is KEPT, the f16 amendment is committed before 2027-02-15 and the live parity check matches
  ≥ 99 % of choices on recorded decisions.
- **SC-007**: The running dry-run bot and recorders are untouched throughout (no restart in their uptime).

## Assumptions

- The 089 runs (committed, results 06c21d4b; pre-registration with amendment 1) are the source of labels; their
  matching (fold, pair, open time) and pair-consistent accounting are reused unchanged.
- "Hold" means what 089's rule-off runs did for the rest of that trade: take-profit off; both time exits off (max
  hold still applies); the −27 % backstop kept after the grace window. The rules' thresholds are not changed globally.
- Early = f00–f07 (2023–24), late = f08–f14 (2025–26), 2022 = four quarters trained on 2023–26 models as in 086/089;
  2022 decisions serve as training data for the screen even though the signal model that produced those trades was
  trained on later data (the labels are outcomes of exits, not of the signal model; disclosed in the
  pre-registration).
- The choice is "hold" when the expected gain is positive: for the logistic model, P(holding better) × the training
  decisions' average gain when holding was better > (1 − P) × their average loss when it was worse; for the tree, the
  leaf's average training label > 0. Fixed in the pre-registration.
- 1-minute candles for all pairs and BTC already exist for 2022–2026 and f15 (used by 086/089); no new downloads.
- Order-book depth and Kraken trade flow are not used (trade flow was fetched only around 088's posts and added
  little there).
- The candidate stays HE2 + S25 + MX unless an arm is KEPT.
