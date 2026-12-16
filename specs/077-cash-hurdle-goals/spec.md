# Feature Specification: Cash-Hurdle Return Goals

**Feature Branch**: `077-cash-hurdle-goals` (spec folder only; commits go to master)

**Created**: 2026-12-16

**Status**: Draft

**Input**: User description: "Cash-hurdle return goals: replace the 10 %/yr return goal with a floor measured against cash, and record and track it for every verdict. Agreed with the user 2026-12-16. Goals: (1) FLOOR (must): excess return over the risk-free (US T-bill) rate of the same period is >= 3 percentage points per year in EACH half separately, net of all costs at the most realistic simulation available (1-minute detail where it exists), and it must also hold on blind forward folds; (2) RISK (must): 2022 stress test loss >= -15 % and chained max drawdown <= 25 % (unchanged); (3) AIM (reported, not required): >= 10 %/yr; (4) CONSISTENCY (unchanged): a change must beat its comparator in both halves. [...] Repo is public: plain words, no personal details."

## Background

Until now a book was judged against a fixed 10 %/yr aim (goals of 2026-12-02). The owner's rethink (2026-12-16): the
minimum a book must do is beat what cash earns with no effort and no risk; more is better, but anything that clearly
beats cash is worth having. A fixed number ignores that cash itself paid about 5 %/yr in 2023-24 and less since, and it
says nothing about how far a backtest can be trusted. The cash floor replaces the 10 % aim as the pass/fail test of a
**book**; the 10 % figure stays as a reported aim.

The test era is the walk-forward f00-f14 (2023-01-01 to 2026-09-07), split into the **early** half (f00-f07, 2023-01
to 2024-12) and the **late** half (f08-f14, 2024-12 to 2026-09). Blind forward folds (f15 and later) are 90 days each.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Every verdict says whether the book beats cash (Priority: P1)

The owner reads a study verdict (a book's %/yr per half) and sees, next to the usual figures, what cash earned in the
same period, the book's return in excess of cash, and whether the cash floor (cash + 3 points, each half) is met.

**Why this priority**: this is the decision the owner now uses to decide whether a book is worth running. Without it
every verdict has to be compared with cash by hand.

**Independent Test**: take one existing verdict (the E2 1-minute check), add the cash columns, and check them by hand
against the published rates for the two halves.

**Acceptance Scenarios**:

1. **Given** a book's %/yr for the early and late halves, **When** its verdict is written, **Then** the verdict also
   shows the cash return of each half, the excess (book minus cash), and FLOOR MET / NOT MET per half and overall.
2. **Given** a book that beats cash by 3.5 points early and 2.9 points late, **When** the floor is judged, **Then** the
   result is NOT MET (late misses) and the report names the half that misses and by how much.
3. **Given** a blind forward fold of 90 days, **When** its verdict is written, **Then** the cash return of exactly
   those 90 days is used, annualised the same way as the book.

---

### User Story 2 - The current candidates are restated against the floor (Priority: P1)

The owner sees one table with every current candidate (Kraken g03 and E2 at the most realistic simulation; binance.us
all3k, cs_aro and the model-free width book w_free) and, for each, the per-half return, cash, excess and floor result,
on the cost basis each was last judged at.

**Why this priority**: it answers "where do we stand?" under the new goal, and decides which track needs work.

**Independent Test**: the table is produced from the committed verdict files alone, and each row can be traced to its
source file and commit.

**Acceptance Scenarios**:

1. **Given** the committed verdicts, **When** the restatement is produced, **Then** each candidate has one row per seed
   (and the seed mean) with its basis named (e.g. "Kraken tiers, 1-minute simulation" or "binance.us costs, before the
   live cost gate").
2. **Given** a candidate whose figures are not yet at realistic costs (binance.us books before the cost gate),
   **When** it is restated, **Then** the row is marked PROVISIONAL with the reason.

---

### User Story 3 - The goals are written down once and used everywhere (Priority: P2)

Anyone reading the project (the owner, the people who watch the public repository, and future sessions) finds the
same four goals, worded the same way, in the plan page, the GitHub plan, the research-log reading guide and the
project's working notes; the result-recording procedure reports the cash floor for every new verdict.

**Why this priority**: the goal only changes decisions if it is applied every time, not only in this session.

**Independent Test**: after the change, record one result with the normal procedure and check that the floor appears
in the verdict, the research-log line and the plan page without extra steps.

**Acceptance Scenarios**:

1. **Given** the next verdict after this feature, **When** it is recorded, **Then** the research-log line states the
   excess over cash for both halves and the floor result.
2. **Given** the public plan page, **When** it is opened, **Then** its goals section shows the floor, risk, aim and
   consistency goals with each candidate's current status, and the old 10 % floor wording is gone.

---

### User Story 4 - The cash rates can be checked and updated (Priority: P3)

The owner (or a watcher) can see where the cash rates come from, which dates they cover, when they were fetched, and
can extend them when a new forward fold needs a newer period.

**Why this priority**: a floor is only as good as its benchmark; it must be traceable and refreshable.

**Independent Test**: the stored rates name their source, series and fetch date; extending them by one month changes
only the new month.

**Acceptance Scenarios**:

1. **Given** a forward fold whose dates go beyond the stored rates, **When** its floor is judged, **Then** the result is
   refused with a message to extend the rates, rather than guessing a rate.

### Edge Cases

- A half or fold with zero trades: the book's return is 0, the excess equals minus cash, and the floor is NOT MET (a
  zero-trade arm stays inconclusive for comparisons, as before).
- Rates missing for some days (weekends, holidays): the rate of the last published day applies.
- Books judged on a different basis (percentage points of their own peak capital): the floor uses the %/yr at the fixed
  10,000 USD test wallet; other bases stay reported but are not floored.
- A book judged at 15-minute candles where a 1-minute simulation exists: the floor uses the 1-minute result and says
  so; if only 15-minute exists, the floor is judged on it and marked as such.
- The 2022 stress year: the risk goal (loss and drawdown) is judged as before; the cash floor is not applied to 2022 on
  its own, but 2022 counts in the full-cycle figure, which is reported.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The project MUST keep a dated record of the US 3-month Treasury bill rate (the cash benchmark) covering at
  least 2022-01-01 to the end of the newest test or forward period, with its source, series name and fetch date.
- **FR-002**: The cash return of any period MUST be computed from that record as the average annual rate over the
  period's days, so that it is directly comparable with a book's %/yr over the same days (simple, not compounded, as the
  books are).
- **FR-003**: For every book judged in %/yr at the fixed test wallet, the verdict MUST add per half (and per blind fold):
  cash %/yr, excess = book %/yr - cash %/yr, and FLOOR MET when excess >= 3.0 points, else NOT MET; overall FLOOR MET
  only when every half meets it.
- **FR-004**: The floor MUST be judged on the most realistic simulation available for that book (1-minute detail where
  it exists, else 15-minute) and on the book's net figures after all costs on that venue; the verdict MUST name the basis.
- **FR-005**: The floor is a goal for a book, not a filter for keeping a change: the existing tiers (KEPT / KEPT_STRONG /
  DROPPED, "beats its comparator in both halves") stay as they are; the floor result is reported next to the tier.
- **FR-006**: A restatement of the current candidates (g03, E2, all3k, cs_aro, w_free; each seed and the seed mean) MUST
  be produced from the committed verdict files, with basis, cash, excess and floor result per half, PROVISIONAL marks
  where costs are not yet realistic, and the source file of each figure.
- **FR-007**: The four goals (FLOOR, RISK, AIM, CONSISTENCY) MUST be written in the same words in: the research-log
  reading guide, the public plan page and its generated GitHub copy, and the project's working notes; the earlier
  10 %/yr floor wording MUST be marked as replaced (dated), not silently deleted.
- **FR-008**: The result-recording procedure MUST report, for every new verdict, the excess over cash per half and the
  floor result, in the research log, the working notes and the plan page.
- **FR-009**: A floor judgement whose period is not fully covered by the stored rates MUST be refused with a clear
  message, never filled with an assumed rate.
- **FR-010**: Nothing in this feature may change a running trading or dry-run bot, a data recorder, or any existing
  verdict file's earlier contents; new fields are added alongside.
- **FR-011**: Fetching the rate data from outside the project needs the owner's permission, asked once before the
  fetch; the stored record is committed so later runs need no download.

### Key Entities

- **Cash rate record**: the daily 3-month T-bill rate (annual %, date), with source, series and fetch date; extended
  over time.
- **Period cash return**: the average annual cash rate over a set of days (a half, a fold, a forward fold).
- **Floor result**: per book and period: book %/yr, cash %/yr, excess, met / not met, basis.
- **Candidate restatement**: one row per candidate and seed: the floor results of both halves, basis, provisional mark,
  source.
- **Goal statement**: the four goals' wording, date, and what it replaced.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 100 % of verdicts recorded after this feature show cash, excess and floor result for both halves (and for
  every blind fold), checked on the next three recorded results.
- **SC-002**: The restatement covers all 5 current candidates on both seeds with no figure that cannot be traced to a
  committed file.
- **SC-003**: A hand check of the cash return for the early and late halves agrees with the stored record to within
  0.01 points.
- **SC-004**: The goals appear with identical wording in all four places (FR-007); no place still states 10 %/yr as the
  pass/fail goal.
- **SC-005**: The owner can answer "does candidate X beat cash by 3 points in each half?" from the plan page alone, in
  under a minute.

## Assumptions

- **Benchmark**: the US 3-month Treasury bill secondary-market rate (daily, annual %) is the cash rate, as the most
  common low-risk alternative for US dollar balances. A money-market fund rate would be within a few tenths of it.
- **Idle balance earns nothing on the exchange**: the book's %/yr is on the whole 10,000 USD test wallet, and the
  exchange pays no interest on idle cash, so the full cash rate is the hurdle (no reduction for time out of the market).
- **Annualisation**: books are reported as simple %/yr (profit / wallet / years), so cash is too (average annual rate),
  with years = days / 365.25 as the books use.
- **Margin**: 3.0 points per year above cash, per half, chosen by the owner 2026-12-16 to absorb the gap between
  backtest and live results (the 1-minute check alone cost 0.6-5.2 points).
- **Blind folds**: a single 90-day fold has no halves; its floor uses the fold's own cash return. Whether a blind fold
  must meet the floor by itself or only the pooled blind folds must is decided when f16 is pre-registered (reported for
  f15 as information only, as f15's rules were fixed before this feature).
- **Taxes and the owner's time are out of scope**: they are real costs but personal; the floor is stated before tax.
- **Earlier verdicts are not re-judged**: their tiers stand; the restatement adds floor columns as information.
- **Data**: the rate series is fetched once (with permission) from a public source (e.g. the Federal Reserve's FRED
  series DTB3) and committed as a small table.
