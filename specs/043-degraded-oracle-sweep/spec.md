# Feature Specification: Degraded-Oracle Sweep

**Feature Branch**: `043-degraded-oracle-sweep` (spec directory; work is committed to master)

**Created**: 2026-11-08

**Status**: Draft

**Input**: User description: "Degraded-oracle sweep: measure how much predictive skill a strategy needs
from a forecaster that replaces a lookahead (leaked) signal. First application: the Ichimoku strategy
(SimpleStrategies/Ichimoku.py). An earlier version used finta's CHIKOU span, which is
close.shift(-chikou_period) = the close 26 bars in the future, as an entry confirmation; that leak made it
backtest very well. The idea is to replace the leaked value with a model prediction (Ridge or NN). Before
building any predictor, gate it cheaply: (1) re-introduce the leaked confirmation bit (close[t+N] >
close[t]) as an oracle, then degrade it with controlled noise (flip the bit with probability p, sweeping
skill from AUC ~0.5 to 1.0, multiple noise seeds per level), and backtest each level to find the
break-even skill (AUC / accuracy) at which the strategy beats its no-confirmation baseline and is
profitable after costs, in both temporal halves (persistence split). (2) Measure the skill actually
achievable on the same target restricted to the bars where the other Ichimoku entry conditions fire
(candidate bars only), using a simple Ridge/logistic on the existing indicator set and the best 038
close-forecast method at N=26, walk-forward with no lookahead. (3) Verdict: build a predictor only if
achievable skill clears break-even; otherwise report the gap. The oracle/noise mechanism must be
strategy-agnostic and reusable for other strategies with a leaked signal (framework stays
strategy-agnostic: no strategy-specific code under Framework/; the strategy registers its leaked signal at
runtime). The oracle variant is test-only and must never be usable live (fail loudly outside backtest).
Timeframe 15m; the existing Ichimoku strategy defaults must be unchanged (byte-identical backtest when the
oracle is off)." Context: the user expects to reuse the same approach on other strategies, so the
mechanism is a reusable instrument, with Ichimoku as its first study.

## Background *(evidence; review on 2026-11-08)*

- **The leak.** finta's `ICHIMOKU` computes the Chikou span as `close.shift(-chikou_period)`. On row t it
  holds close[t+26], the close 26 candles (6.5 h at 15m) in the future. As an entry condition ("Chikou
  above price") it reads "close will be higher in 26 candles". Tenkan, Kijun and both Senkou spans are
  causal (trailing rolling windows plus a positive shift).
- **Independent confirmation.** The 037 indicator screen's truncation test failed
  `Ehlers_Ichimoku:chikou_span` as lookahead and excluded it.
- **Current state.** Neither `SimpleStrategies/Ichimoku.py` nor `SimpleStrategies/Ehlers_Ichimoku.py`
  uses the Chikou column in a condition today. Their "lagging" / "chikou_bullish" filters compare close
  with close N candles *ago*, which is causal. The leaky version predates the strategies repo history,
  so the exact original rule is not recoverable. This study re-creates it as
  `close[t+N] > close[t]` with N = the strategy's `entry_chikou_period` (26).
- **Related evidence on the same target.** 038 tested 13 forecasting methods on the N-candle return for
  N=1–96. None beat the 30 bp round trip; the best trend timing (Holt/AR) added 10–25 bp over random at
  N ≥ 16. 039 NNPredict (8 models) lost standalone. None of those studies asked the narrower question
  posed here: how much skill is needed *on the bars where Ichimoku already wants to enter*, for one
  confirmation bit.
- **Noise shape matters.** Flipping the bit uniformly at random spreads errors evenly across big and
  small moves. A real forecaster errs mostly on small moves, which cost little. Two noise models are
  therefore swept (see FR-006), so the break-even is not an artefact of the noise shape.

## User Scenarios & Testing *(mandatory)*

The user is the researcher. For a strategy whose good backtest came from a leaked future value, they
want to know, before building any predictor, how good that predictor would have to be and whether
anything available today is that good. The outcome is a go/no-go verdict with the gap stated, not a
strategy.

### User Story 1 - A reusable, safe oracle instrument (Priority: P1)

Any strategy can declare a leaked signal (a future-dependent value and how it enters the entry rule). The
researcher can then run that strategy in three modes: off (unchanged), perfect oracle, and oracle degraded
to a chosen skill level with a chosen noise seed. The instrument cannot run outside a backtest.

**Why this priority**: Every other story reads this instrument, and the user wants to reuse it on other
strategies. A version that leaks into live trading, or that changes the strategy when off, is worse than
none.

**Independent Test**: Run Ichimoku with the oracle off and compare against the current strategy on the
same pinned range. Results must be byte-identical. Then start the oracle variant in a non-backtest mode
and confirm that it refuses to start.

**Acceptance Scenarios**:

1. **Given** the oracle is off (the default), **When** Ichimoku is backtested on a pinned range, **Then**
   the trades file is byte-identical to the current strategy's.
2. **Given** the oracle is enabled, **When** the strategy is started in dry-run, live, or any mode other
   than backtest/hyperopt, **Then** it stops at startup with an error naming the oracle. It never runs
   with the oracle silently disabled.
3. **Given** a perfect oracle (skill 1.0), **When** Ichimoku is backtested, **Then** entry-candidate
   counts and trades differ from the oracle-off run (liveness), and the realised hit rate of the
   confirmation bit on entered bars is exactly 1.0.
4. **Given** a degraded level and a noise seed, **When** the same run is repeated, **Then** results are
   bit-identical. A different seed gives different entries.
5. **Given** the framework code, **When** it is inspected, **Then** it contains no Ichimoku-specific
   code. Ichimoku registers its leaked signal from the strategy file.

---

### User Story 2 - Break-even skill curve (Priority: P1)

The researcher sees backtest outcome as a function of oracle skill, from coin flip to perfect, for each
noise model, with uncertainty across noise seeds, per era (E0, early, late). They also see the skill at which the curve
crosses (a) the no-confirmation baseline and (b) zero profit after costs.

**Why this priority**: This is the gate itself. It turns "the leaked version was great" into a number a
predictor has to beat.

**Independent Test**: Check the two ends of the curve. At skill 0.5 the confirmation is random, so the
result must match the baseline thinned at random (same expected trade rate, P&L statistically
indistinguishable from the baseline). At skill 1.0 it must match the perfect-oracle run from Story 1.

**Acceptance Scenarios**:

1. **Given** the skill grid and noise seeds, **When** the sweep runs, **Then** each (noise model, skill,
   seed) produces one backtest across all folds. The report shows profit, trade count, and drawdown per
   era, with the spread across seeds.
2. **Given** the curves, **When** break-even is computed, **Then** the report states, per era (E0,
   early, late), the lowest skill at which the strategy beats the baseline and the lowest skill at
   which it is profitable after costs, or states that no level qualifies.
3. **Given** skill is defined on the bars that matter, **When** a level is reported, **Then** its skill
   is measured on entry-candidate bars (bars where every non-oracle entry condition holds), not on all
   bars.

---

### User Story 3 - Achievable skill on candidate bars (Priority: P1)

The researcher sees how well real, causal predictors forecast the same confirmation bit on the same
candidate bars, walk-forward, in the same skill units as Story 2.

**Why this priority**: Break-even alone is not a decision. It must be compared with what can actually be
achieved.

**Independent Test**: Retrain a predictor on shuffled targets. Its skill must be indistinguishable from
0.5. Then truncate the data at an earlier candle and confirm that every feature value up to the cut is
unchanged.

**Acceptance Scenarios**:

1. **Given** the candidate bars of each window, **When** a regularised linear model (logistic) is
   trained on the causal indicator set of FR-010, **Then** its out-of-sample skill on the test fold is reported
   per era, with uncertainty that respects overlapping 26-candle targets.
2. **Given** 038's best trend forecasters (AR, Holt) at N=26, **When** its forecast is turned into the same bit, **Then**
   its skill is reported in the same units.
3. **Given** any predictor, **When** it is trained, **Then** its training labels end at least N candles
   before the first test candle, and all fitted preprocessing is fitted on the training span only.

---

### User Story 4 - Verdict and gap (Priority: P1)

The researcher gets one result: BUILD (achievable skill clears break-even in every era),
DON'T BUILD (it does not, with the gap in skill units), or INCONCLUSIVE. The decision rule is written
down and committed before any sweep result is read.

**Why this priority**: This is the question the feature exists to answer.

**Independent Test**: Confirm that the rule file's commit predates every result file, and that the
verdict tool refuses to run otherwise.

**Acceptance Scenarios**:

1. **Given** the committed rule and both sets of results, **When** the verdict runs, **Then** it prints
   one verdict with the break-even skill, the best achievable skill, and the gap, per era.
2. **Given** a DON'T BUILD verdict, **When** it is recorded, **Then** it is recorded as a completed
   negative result with the same weight as a positive one, and it names the skill a predictor would
   need.

---

### User Story 5 - Reuse on a second strategy (Priority: P3)

The researcher can point the instrument at another strategy with a leaked signal by adding a
registration in that strategy only.

**Why this priority**: The user expects to reuse this. It is not needed for the Ichimoku verdict.

**Independent Test**: A minimal test strategy registers a trivial leaked signal. All of Story 1's
acceptance checks pass for it without any framework change.

**Acceptance Scenarios**:

1. **Given** a second strategy with a registered leaked signal, **When** the sweep is run on it, **Then**
   it produces the same report without any edit outside that strategy's file and its configuration.

### Edge Cases

- **End of data.** The last N candles have no future close, so the oracle is undefined there. Those bars
  are not eligible for entry in oracle modes, and the count is reported. In off mode they are untouched,
  so off mode stays byte-identical.
- **Few candidate bars.** If an era has too few candidate bars to estimate skill (below the
  pre-registered minimum), that cell is INCONCLUSIVE and is never scored as zero.
- **Ties.** A future close exactly equal to the current close counts as "not higher" (bit = 0).
- **Zero-volume candles.** On binance.us thin pairs, repeated closes inflate ties. The tie share on
  candidate bars is reported.
- **Overlapping targets.** Consecutive 26-candle targets overlap, which inflates naive significance.
  Uncertainty uses block resampling of at least N candles or equivalent.
- **Seed variance vs signal.** At mid-skill levels, noise seeds give different entry sets. A difference
  between levels counts only if it exceeds the seed spread.
- **Exits.** Only the entry confirmation receives the oracle. If the strategy's exit rule also reads the
  leaked value in a future application, that is a separate registered signal and is reported separately.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The instrument MUST let a strategy register leaked signals at runtime, each with the
  future-dependent true value and the horizon N it looks ahead. A strategy class selects one
  registered signal, which confirms its final entry signal (an AND after every other entry condition
  and guard). The framework MUST contain no strategy-specific code.
- **FR-002**: Oracle modes MUST be: off (default), perfect, and degraded (noise model, skill level,
  seed). Off MUST be byte-identical to the strategy without the instrument.
- **FR-003**: Any oracle mode other than off MUST cause startup to fail with an explicit error in every
  run mode except backtesting (and hyperopt, if used for the sweep). There MUST be no path that runs
  live or dry-run with an oracle enabled or silently disabled.
- **FR-004**: The Ichimoku oracle MUST be `close[t+N] > close[t]` with N = `entry_chikou_period`
  (default 26), applied as an additional AND condition on the entry signal only. All other entry and exit
  logic, guards and stops MUST be unchanged.
- **FR-005**: Skill MUST be reported as balanced accuracy (BA, which equals the AUC of a binary
  score), plain accuracy and precision of the confirmation bit against the true bit,
  measured on entry-candidate bars (all non-oracle entry conditions true). The skill grid MUST span 0.5
  to 1.0 with at least 6 levels, including both ends.
- **FR-006**: Two noise models MUST be swept: (a) **flip**: the true bit is inverted with probability p,
  independent of move size; (b) **magnitude-aware**: noise is added to the true N-candle return and the
  bit is taken from the noisy value, so errors concentrate on small moves. Both MUST be calibrated so
  their reported skill uses the same units.
- **FR-007**: Each degraded level MUST be run with at least 5 noise seeds. Results MUST be reproducible
  per seed.
- **FR-008**: Evaluation MUST use the 10 NNNC pairs at 15m in three eras: the existing walk-forward
  folds split into their early and late halves, plus a distant era E0 (calendar 2022). This is
  possible because the strategy needs no training. Time ranges are pinned, execution is realistic
  (volume/liquidity constraints active), and costs are fees plus slippage deducted per trade (5 bp per
  side, 30 bp round trip, as in 038; the 036 cost model is not yet available). Results MUST also be
  shown at at least one higher slippage level.
- **FR-009**: The baseline MUST be the current Ichimoku strategy (oracle off). Break-even MUST be
  reported against both the baseline and zero profit after costs, per era and per noise model. The
  magnitude-aware model governs the verdict; flip is reported as the pessimistic bound.
- **FR-010**: Achievable skill MUST be measured walk-forward on the same candidate bars for: a
  regularised linear classifier on a causal indicator set (the strategy's own indicators, lagged
  returns and 037's strongest column), and 038's best trend forecasters (AR, Holt) at N=26.
  Training labels MUST end at least N candles before the test span. All fitted preprocessing MUST be
  per-fold, training-span only. A shuffled-target control MUST score skill indistinguishable from 0.5,
  or no achievable-skill result is reported.
- **FR-011**: The verdict rule (thresholds, every-era requirement, minimum candidate count, how seed
  spread enters) MUST be committed before any sweep result is read. The verdict tool MUST refuse to run
  if the rule file is newer than, or uncommitted relative to, the results. "Before any result is
  read" includes the instrument and census runs. The rule is committed before the first oracle
  backtest of any kind.
- **FR-012**: Every run MUST report trade count. A zero-trade cell is INCONCLUSIVE, never zero return.
- **FR-013**: The study MUST produce a written report in the feature directory: break-even curves, the
  achievable-skill table, the verdict and gap, and the liveness and byte-identity checks.
- **FR-014**: The primary predictor's own out-of-sample bit MUST also be backtested as an arm
  (replay mode, entries confirmed by the predictor instead of the noisy oracle). Its realised P&L per
  era MUST be reported next to the P&L the break-even curve predicts at its BA, so the BA-to-P&L
  mapping is checked on a real predictor (Constitution III). A BUILD verdict licenses a separate
  predictor feature that must itself pass on P&L. It is never adoption.

### Key Entities

- **Leaked signal**: a named future-dependent value registered by a strategy, with its horizon N. It
  confirms the strategy's final entry signal.
- **Oracle level**: (noise model, target skill, seed) → a degraded confirmation series, plus its realised
  skill on candidate bars.
- **Sweep cell**: one backtest of one oracle level across all folds: profit, trades, drawdown per era.
- **Achievable-skill result**: one causal predictor's out-of-sample skill on candidate bars, per era,
  with uncertainty.
- **Verdict**: BUILD / DON'T BUILD / INCONCLUSIVE, with break-even skill, best achievable skill and the
  gap.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: With the oracle off, Ichimoku results are byte-identical to the current strategy on the
  pinned range (100% of trades match).
- **SC-002**: Every attempt to start an oracle-enabled strategy outside backtesting fails at startup
  (0 runs proceed).
- **SC-003**: The perfect-oracle run changes the trade set relative to the baseline, and its confirmation
  hit rate on entered trades is 100%.
- **SC-004**: At skill 0.5 (a pure coin-flip confirmation), realised skill is 0.5 ± 0.02, and profit
  per trade is within the seed spread of the baseline's, which shows the noise is independent of
  outcome. At skill 1.0 the realised skill is exactly 1.0. Both ends are checked before any mid-level
  result is read.
- **SC-005**: The report states a break-even skill (or "none") per noise model and per era, and a best
  achievable skill per predictor and per era, all in the same units.
- **SC-006**: The final verdict is one of three outcomes, decided by a rule committed before results
  existed, and states the skill gap.
- **SC-007**: A second strategy can use the instrument with changes confined to that strategy's own file
  (0 framework edits).
- **SC-008**: The replay arm's realised P&L is reported per era beside the curve's prediction at its
  BA.

## Assumptions

- The original leaky rule was "Chikou above current close", i.e. `close[t+26] > close[t]`. Variants such
  as "Chikou above the cloud 26 candles back" are not reconstructed. The recreated rule is the standard
  Chikou confirmation, and it is stated in the report.
- Skill units: balanced accuracy on candidate bars. For the flip model, BA equals 1 − p in
  expectation for any class balance. It is still measured per run and era, never assumed.
- The SC-001 byte check runs on the full fold span (2023-01-01 → 2026-09-07) as a plain backtest. The
  fold harness cannot run plain `Ichimoku`, because its preflight admits only trigger or leak-oracle
  classes.
- The noise sweep reuses freqtrade backtesting through the existing walk-forward harness. No new
  backtest engine is built.
- The linear predictor uses a causal feature set built for Ichimoku's candidate bars: lagged
  returns, the strategy's own indicators (Ichimoku lines, RSI, ADX, ATR%, Bollinger width, volume,
  1 h trend) and 037's strongest column (`atr_pct_roll`). The 037 tables are keyed to a different
  candidate set (gbb), and rebuilding them would cost ~10 h. Every feature passes a truncation test.
- Costs: exchange fee (0.10% per side, applied by the backtest) plus slippage of 5 bp per side
  (30 bp round trip), with 15 bp per side as a sensitivity level. The verdict may be restated when
  the 036 cost model opens.
- XRP has no data from 2021-01 to 2023-07, so E0 runs on 9 pairs.
- This feature does not build or tune the production predictor. A BUILD verdict leads to a separate
  feature.
- Work is committed to master in the strategies repository. Only files this feature touches are staged.
