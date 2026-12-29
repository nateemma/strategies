# Feature Specification: One strategy that trades long and short

**Feature Branch**: none (this repo commits to master)

**Created**: 2026-12-29

**Status**: Draft

**Input**: User description: "Combined long/short strategy class (backlog B44 step 4): longs on the current ten coins with models, guards and exits unchanged; shorts by study 117's frozen rule on a fixed list of other liquid Binance USD-M futures coins with their own exits and stop; optional switch, off by default, to sell an open long on a short signal; backtests on Binance global futures only"

**Added 2026-12-29** (owner): "is this going to create a new strategy family derived from NNNC? If so, can you make the base class use the
'best' configurations that we are testing? This is just so that someone else (with access to binance global) can just train and
run the base strategy"

## Why

Studies 117 to 119 found a shorting rule that needs no model: short a coin that is already falling near its 7-day low.
It made +21.0 / +9.4 %/yr (early / late) and +49.3 % in 2022 on coins it had never seen, and passed its test on 2020
and 2021 only just. The long book loses in years like 2022, and the two sides hardly move together (weekly correlation
about 0.1). So far they have only been added up on paper, each with its own money. This feature puts both in one
strategy with one wallet, to learn whether the sum survives a real backtest.

Study 121 settled the layout: on the same coins, the two sides want the same coin at the same moment, so each side gets
its own coins.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Shorts behave in a full backtest as they did in the studies (Priority: P1)

The owner runs the strategy with only its short side on and gets the trades the replay studies predicted.

**Why this priority**: the shared code is long-only today (custom exits skip shorts, and the stop used after 24 hours is
the wrong way round for them). Until the short side is right, no combined result means anything.

**Independent Test**: backtest the short side alone and compare it trade by trade with the replay on the same coins and
dates.

**Acceptance Scenarios**:

1. **Given** a listed short coin whose signal is on at a check time, **When** no short is open on it, **Then** a short of the
   set size opens at the next bar.
2. **Given** an open short, **When** price falls 8 %, rises 4 % or five days pass, **Then** it closes for that reason, and no
   long-side exit, grace period or stop ever touches it.
3. **Given** a long coin, **When** its short signal is on, **Then** no short opens on it.

---

### User Story 2 - The long side is unchanged (Priority: P1)

The owner can trust that adding shorts did not alter the long strategy, here or in any strategy already in use.

**Why this priority**: running bots and the blind test in February 2027 depend on the shared code.

**Independent Test**: rerun existing strategies before and after the change and compare results; run the new strategy with
shorts off against the existing long strategy on the same candles.

**Acceptance Scenarios**:

1. **Given** the existing strategies, **When** they are backtested before and after this feature, **Then** their trades are identical.
2. **Given** the new strategy with shorts off, **When** run on the same candles, coins and settings as the long strategy, **Then** the
   trades are identical, except for funding when run as futures.
3. **Given** the long side's models, **When** the short coins are added, **Then** the models are not retrained, do not read the short
   coins, and never open a long on one.

---

### User Story 3 - Both sides together, judged against the goals (Priority: P2)

The owner sees one result for long and short sharing one wallet, next to each side alone.

**Why this priority**: this is the question the feature exists to answer, and it needs stories 1 and 2 first.

**Independent Test**: one run per period (2022, early, late) with both sides on, read against rules written down beforehand.

**Acceptance Scenarios**:

1. **Given** both sides on, **When** the backtest ends, **Then** the report shows return, drawdown and cash excess for long, short and
   both, plus how many trades of each side were refused for lack of money or slots.
2. **Given** a result, **When** it is read, **Then** the pass rule was committed before the run.

---

### User Story 4 - Someone else trains and runs the base strategy (Priority: P2)

A person with Binance global access, who knows nothing of our studies, downloads the data, trains the base strategy and runs it.

**Why this priority**: the best configuration exists today only as a tall stack of research classes. Some parts work only in
backtests, and some numbers were worked out by hand for each test period. Nobody else could use it.

**Independent Test**: in a clean copy of the repo without our saved models or research outputs, follow the written steps from
data download to a finished backtest and a started dry run.

**Acceptance Scenarios**:

1. **Given** a clean copy and the supplied settings file, **When** the person follows the steps, **Then** the models train, everything the long
   side needs to size its trades is worked out from the same training data and saved beside the model, and both sides trade.
2. **Given** no trained model, **When** a dry or live run starts, **Then** it refuses and says how to train.
3. **Given** the base strategy, **When** its settings are read, **Then** the best configuration is the default and nothing needs switching on.

---

### User Story 5 - Test selling a long on a short signal (Priority: P3)

The owner can turn on a switch that closes an open long when that coin's own short signal appears, as crash insurance.

**Why this priority**: study 121 found it helps in 2022 (+8.2 points) and costs in calmer years (-3.5 %/yr early, +1.2 late).
A replay cannot show a freed coin taking a new long, so only a backtest can price it.

**Independent Test**: the same backtest with the switch on and off.

**Acceptance Scenarios**:

1. **Given** the switch off (the default), **When** a short signal appears on a coin held long, **Then** nothing happens.
2. **Given** the switch on, **When** a short signal appears after the long opened, **Then** the long closes at the next bar with its own
   exit reason, and no short opens on that coin.

### Edge Cases

- **Wallet full.** Both sides want money at the same moments: in the replay, together they pass the wallet under 1 % of the
  time, but about 9 % of shorts and 5 % of longs open in those moments. First come, first served; every refusal is counted.
- **A short coin stops trading** while held: it closes at its last price and is reported.
- **Gaps in a coin's history, ticker reuse or a token split**: the signal starts again after a gap of more than a day, and no
  trade spans one.
- **A coin with less than about 97 days of history**: no signal until the 7-day low has a full 90-day ranking.
- **A coin leaves the list** while a short is open on it: the short runs to its own exit.
- **Target and stop both reached in the same bar**: the stop counts.
- **Funding data missing** for a coin and month: reported, never silently treated as zero.
- **A period containing shorts opened from 2026-12-28 on**: refused (see FR-014).

## Requirements *(mandatory)*

### Functional Requirements

**Coins**

- **FR-001**: Each coin MUST belong to one side only. Longs trade the current ten coins; shorts trade a separate list of 30.
- **FR-002**: The short list MUST be fixed within a test period and chosen by study 109's rule, using only data from before that
  period. It MUST NOT be today's list applied to the past, and MUST NOT change while a period runs.
- **FR-003**: The rules MUST be the same for every coin of a side; no coin has its own settings.

**Short side**

- **FR-004**: The entry MUST be study 117's rule unchanged: height above the 7-day low in the lowest tenth of the coin's last 90
  days, and price down over 24 hours, checked every four hours, without a model.
- **FR-005**: The exits MUST be 117's: target 8 %, stop 4 %, at most five days, and nothing else.
- **FR-006**: Each short MUST be 300 on a 10,000 wallet (30 coins at 300 is the mean of the three ten-coin books studied), without
  leverage and never added to.
- **FR-007**: The hour of the four-hourly check MUST be a setting. Results are judged on the mean of all four; the best one MUST NOT
  be picked from results.

**Long side**

- **FR-008**: Long entries, models, stakes, guards, stops and exits MUST be those of the existing long book (HE2 + S25), inherited, not copied, for the
  judged comparison. The base strategy's default is FR-018's configuration.
- **FR-009**: Our tests MUST reuse the existing models. Anyone else trains their own. Either way, training MUST use the long coins only.

**Both**

- **FR-010**: Each side MUST be switchable off, so that either can be tested alone.
- **FR-011**: A switch, off by default, MUST close an open long when its coin's short signal appears after the long opened.
- **FR-012**: Both sides MUST share one wallet, with first come, first served, and every refused trade counted by side.
- **FR-013**: The strategy MUST be able to run in backtest, dry-run and live mode on Binance global futures, and refuse any other market.
  We ourselves run backtests only; its description MUST say that the results are provisional and name the short side's weak points.
- **FR-014**: No result may be computed for shorts opened from 2026-12-28 on before the forward test's first reading on 2027-07-05.
- **FR-015**: Fees, spread, worse stop fills and funding on both sides MUST be in every judged result.
- **FR-016**: Changes to shared code MUST leave every existing strategy's results identical, and MUST NOT add strategy-specific code there.

**A base others can use**

- **FR-017**: The feature MUST be a new family derived from NNNC, with one base strategy; variants change the base, not the reverse.
- **FR-018**: The base's defaults MUST be the best configuration we have for Binance global: crash hold and maker entries (HE2), quarter
  stakes in BTC bear phases (S25) and the stronger volatility sizing (104). Maker exits are chosen by one test (see Assumptions).
- **FR-019**: Every number now frozen by hand for each test period (the band-width cut and the volatility reference) MUST be worked out from the
  training data when the model is trained, saved with it, and used the same way in every mode.
- **FR-020**: The base MUST NOT need anything from the research folders or our saved files.
- **FR-021**: A settings file with both coin lists, a command that rebuilds the short list from recent data, and short written steps MUST
  be supplied.
- **FR-022**: When a better configuration is confirmed, changing the base MUST be a recorded decision, not a side effect.

### Key Entities

- **Side**: long or short; owns its coins, entry rule, trade size and exits.
- **Short list**: 30 coins, the period they serve, and the last date of the data used to choose them.
- **Short signal**: for a coin and check time, on, off, or not enough history.
- **Refused trade**: side, coin, time and reason (money or slots).

## Success Criteria *(mandatory)*

### Measurable Outcomes

**The build is right when:**

- **SC-001**: At least 99 % of the shorts in a short-only backtest match the replay by coin and opening time, and at least 95 % also match
  by exit reason; the difference in yearly return is at most 1 point in each period and explained if larger.
- **SC-002**: Existing strategies give identical trades before and after (100 %), and so does the new strategy with shorts off on the same
  candles.
- **SC-003**: Signals worked out from data cut off at a given moment equal those from the full data in every case tested (at least 300).
- **SC-009**: Following only the written steps in a clean copy, the base trains, backtests and starts a dry run without edits.
- **SC-010**: With our frozen numbers put in, the base's long side gives the same trades as the research version of the same configuration;
  with its own learned numbers, the difference in yearly return is reported.
- **SC-004**: Every switch and setting is shown to change trades when turned.

**The strategy is worth keeping as a candidate when, with rules committed before the run, both sides together:**

- **SC-005**: beat cash by at least 3 points a year in the early half and in the late half;
- **SC-006**: lose at most 15 % in 2022, with drawdown within 25 % over all periods;
- **SC-007**: beat the long side alone on the same futures candles in 2022 and in at least one half, and lose at most 1 point a year in the other;
- **SC-008**: beat at least 90 % of copies whose short signals are shifted to random days, over the early and late halves together.

Any result stays provisional: every period has been studied before. The forward test (120) and the blind fold decide.

## Assumptions

- **Long book**: HE2 + S25, because the short studies were measured beside it. The newer exit and volatility versions come later.
- **Maker exits**: on Binance global they cost the late half (12.1 %/yr without, 7.3 with), but volatility sizing has only been tested with
  them (43.9 / 23.7 %/yr early / late, 2022 -4.0 %). One backtest without them decides the default, by a rule set beforehand.
- **"Best" is provisional**: these settings were chosen on years already studied; the blind fold from February 2027 checks them.
- **30 short coins, not 10**: the studies averaged three lists of ten; one list of 30 at a third of the size holds the same
  total and avoids choosing a panel.
- **One list per test period**: the replay renewed its lists every month. A list held for a whole period is closer to a fixed live
  list, and its effect is measured by replaying the short rule on the same lists first.
- **Long side on futures prices**: the models were trained on spot candles, and futures prices differ by about 0.1 %. The long side's result
  on futures is reported next to its spot result.
- **Public Binance archive data** covers candles and funding for all listed coins, including delisted ones.
- **Checked against the constitution** (1.2.1): one distant era (2022), realistic execution, proof that settings act, no coin-specific
  code, and shared code free of strategy specifics. Principle IX: the two sides' weekly correlation is about 0.1.

## Out of scope

- Our own dry or live trading, Kraken and Binance.US (no shorting there), leverage, a model for shorts, tuning any number of 117's rule,
  hedging, and changes to running bots or the blind test.
