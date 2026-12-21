# Feature Specification: Kraken live path for the crash hold, bear stake and maker exits

**Feature Branch**: master (no branch; repo works on master)

**Created**: 2026-12-21

**Status**: Draft

**Input**: Backlog item B18, from the 2026-12-21 live-readiness audit (`research/venue_kraken/LIVE_READINESS.md`).
The candidate Kraken book HE2+S25+MX (and its MXC variant) has three parts that act only in backtests. In a
dry-run or live bot they switch themselves off, and the files they read have no live producer and have gone stale
(crash flags end 2026-08-22, the BTC file ends 2026-09-30). A missing or stale input fails silently: no crash flag,
never a bear day. The dry-run bot therefore cannot test the book the f16 blind fold judges.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Inputs that stay fresh and fail loudly (Priority: P1)

The owner wants the crash flag and the BTC 200-day regime computed from data a running bot actually has, kept
fresh every day, and refusing to pass a stale value off as a real one.

**Why this priority**: Every other part depends on correct inputs. Today a stale input silently changes stakes
and exits, which is worse than no feature.

**Independent Test**: Run the producers over the recorded Kraken 15-minute bars since 2026-12-07 and compare with
the research builders run on the same bars. Then make an input stale on purpose and confirm the warning and the
stated safe default.

**Acceptance Scenarios**:

1. **Given** the 10 traded pairs' 15-minute bars, **When** the crash producer runs at a bar, **Then** its flag equals
   the research rule (at least 5 of the 10 pairs down at least 5 % over 4 hours, or such a bar within the last
   2 hours) on that bar.
2. **Given** a BTC/USD daily file refreshed daily, with at least 201 daily closes, **When** the regime is read for a
   day, **Then** it says bear exactly when the previous daily close is below the 200-day average of daily closes.
3. **Given** the BTC daily file is older than 2 days, or fewer than 8 of the 10 pairs have a bar in the last
   30 minutes, **When** an input is needed, **Then** a warning is written to the bot log and to a status file, and the
   safe default applies: bear (quarter stake) for the regime, not flagged (the book's normal −5 % cut) for crashes.

---

### User Story 2 - The same code acts in dry-run and live without changing any backtest (Priority: P1)

The owner wants the book's parts to act in a dry-run bot, while every past backtest result stays exactly as it was.

**Why this priority**: The recorded verdicts (082 to 090) and the f16 pre-registration rest on today's backtest
behaviour; any change there would invalidate them.

**Independent Test**: Re-run the recorded fold results of the 086 MX book and the 090 arm's comparator and compare
trade by trade with the committed results.

**Acceptance Scenarios**:

1. **Given** the change, **When** the 086 MX book's folds (seed 1, 1-minute detail) are re-run, **Then** every trade
   (pair, open, close, stake, exit reason, profit) equals the committed result.
2. **Given** a dry-run bot on the book's class, **When** an entry happens on a crash-flagged bar, a bear day, or a
   custom exit fires, **Then** the hold, the quarter stake and the maker exit act as in a backtest, and each decision
   is logged with its inputs.

---

### User Story 3 - Maker exits that work with real orders (Priority: P2)

The owner wants the maker exit (post one tick above, rest 15 minutes, then sell at market) to work with the
exchange's order handling, and a dry-run configuration that does not cancel orders before the book's own rules.

**Why this priority**: Needed for the switch, but only after inputs and switches are right.

**Independent Test**: In a dry-run on a test port with a separate database (never the running bot), a fired custom
exit places a post-only limit one tick above, re-prices to a market sale after 15 minutes if unfilled, and an
unfilled maker entry lives longer than one 15-minute bar.

**Acceptance Scenarios**:

1. **Given** the proposed configuration, **When** it is checked, **Then** exits are limit orders, the entry timeout is
   longer than one 15-minute bar, and every other setting equals the running dry-run configuration.
2. **Given** a post that has not filled after 15 minutes, **When** the next check runs, **Then** the order is replaced
   by a market sale, as in the backtest.

---

### User Story 4 - Parity and a switch runbook (Priority: P2)

The owner wants evidence that a bot on the new code would have made the backtest's decisions, and a short list of
commands for the switch, which stays the owner's decision.

**Independent Test**: A replay of 2026-12-07 onward with the live producers' inputs equals the backtest with the
research inputs, trade by trade; the runbook lists commands only.

**Acceptance Scenarios**:

1. **Given** recorded bars since 2026-12-07, **When** the book is backtested once with research inputs and once with
   the live producers' inputs, **Then** the trades, stakes and hold decisions are identical, or every difference is
   listed with its cause.
2. **Given** the runbook, **When** the owner reads it, **Then** it gives the stop, config, class and start commands,
   the checks to run after start, and the way back to g03.

### Edge Cases

- A pair delisted, renamed or missing bars: counts as not down; fewer than 8 pairs with fresh bars triggers the stale
  warning.
- BTC/USD vs BTC/USDT: the research regime used BTC/USDT; a day whose previous close is within 0.5 % of the average
  may differ. Such days are listed, not hidden.
- Bot restart: the crash flag needs 6 hours of bars (4 hours + 2 hours after); startup history (720 bars) covers it.
- The daily refresh fails: the 2-day staleness rule catches it; the regime falls to bear (quarter stake), never to
  full stake.
- The exchange rejects a post-only order (it would cross): treated as unfilled; the fallback sells at market.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The crash flag MUST be computed from the bot's own 15-minute bars of the 10 traded /USD pairs, with the
  research rule unchanged (thresholds 5 of 10, −5 %, 4 hours, 2 hours after).
- **FR-002**: A daily job MUST refresh a local BTC/USD daily file from Kraken's public data, keeping at least 201
  daily closes; the job MUST NOT touch the running bots or recorders.
- **FR-003**: Each input MUST carry a freshness check; when stale or missing it MUST warn in the bot log and a status
  file and use the safe default (regime: bear; crash: not flagged).
- **FR-004**: The three parts MUST act in dry-run and live; in backtests their behaviour MUST stay exactly as
  committed (same inputs, same decisions).
- **FR-005**: Every live decision (flag, regime, hold, stake factor, exit post, fallback) MUST be logged with its
  inputs, so it can be compared with a backtest later.
- **FR-006**: The maker exit MUST work with real order handling: post-only limit one tick above the bar close, 15
  minutes rest, then a market sale.
- **FR-007**: A proposed dry-run configuration MUST be written as a new file (limit exits, entry timeout longer than
  one 15-minute bar, otherwise identical to the running one) and MUST NOT be applied.
- **FR-008**: A parity check MUST compare producers with research builders on recorded bars since 2026-12-07, and a
  replay with live inputs against the backtest with research inputs.
- **FR-009**: A switch runbook MUST list commands only (stop, config, class, start, checks, revert to g03); running
  it stays the owner's decision.
- **FR-010**: Nothing in this feature may stop, restart, reconfigure or read the live database of the running bots or
  recorders; dry-run tests use a separate port and database.

### Key Entities

- **Crash flag**: per 15-minute bar; flagged or not; source bars; freshness (pairs with a recent bar).
- **BTC regime**: per day; bear or not; previous close, 200-day average, file date.
- **Status file**: latest freshness of each input, warnings, and when each safe default applied.
- **Decision log**: per trade decision; the inputs and the outcome.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: On all recorded 15-minute bars since 2026-12-07, the crash flag from the producer equals the research
  rule on 100 % of bars.
- **SC-002**: Bear days from the BTC/USD daily file agree with the research regime on at least 99 % of the days both
  cover (the daily file holds up to 720 days), and every disagreement is a day within 0.5 % of the 200-day average.
- **SC-003**: The 086 MX book's committed folds (seed 1) reproduce trade for trade after the change (0 differences).
- **SC-004**: The replay since 2026-12-07 with live inputs equals the backtest with research inputs: 0 unexplained
  differences in trades, stakes or hold decisions.
- **SC-005**: A stale input is reported within one bot cycle, and the stated safe default applies in 100 % of
  staleness tests.
- **SC-006**: The running bots and recorders are untouched: same processes before and after, no writes to their
  databases.

## Assumptions

- Kraken's public daily OHLC data reaches back at least 201 days (it returns up to 720 candles), so no history store
  beyond a local file is needed; downloading public data is a standing OK.
- The traded pair list is the book's 10 /USD pairs; the crash rule is applied to the same pairs live as in research.
- The safe defaults lean conservative: when unsure, smaller stakes (bear) and the normal cut (no hold).
- Whether and when the bot moves to this book, and whether it is MX or MXC, is the owner's decision (backlog Q1);
  the runbook covers both classes.
- MXC's 1-minute input is out of scope here beyond noting it: the live version of 088's features was checked
  separately (088 live parity PASS); wiring it into the bot is a later item if MXC is chosen.
