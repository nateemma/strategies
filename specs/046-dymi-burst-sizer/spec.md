# Feature Specification: dymi_period burst sizer on the gbb width book

**Feature Branch**: `046-dymi-burst-sizer` (commits go to master in the nested strategies repo; no branch)

**Created**: 2026-11-09

**Status**: Draft

**Input**: User description: "dymi_period burst sizer on the gbb width book (follow-up to 045)"

## Background

045 (indicator value-of-information screen, commit 75c3e318) ended CANDIDATES [`base:dymi_period`]. The
column's "future" bit was its present state: on 97% of the width book's trades it equals
`dymi_period[t] < 14`. That is a **volatility burst** at the signal bar (the dynamic DYMI period drops from 14
to 7 or 5 when 5-bar volatility is ≥ ~1.5× its 10-bar mean). In 045's offline split of the 044 off-arm trades
(1583 trades, 10 pairs), burst trades (~27%) earned per trade:

| Era | Book | Burst | Non-burst |
|---|---|---|---|
| E0 (2022) | −2.66 | +8.26 | −6.23 |
| early | +7.96 | +12.73 | +5.79 |
| late | +2.59 | +10.09 | +0.16 |

The gap held at 15 bp/side and within both halves of `atr_pct_roll` (Spearman with the burst −0.09). Offline
splits ignore re-sequencing (a smaller stake on one trade changes the wallet for later trades), so the
lead needs a real backtest. Both halves of the book are profitable in early, so a filter can't beat the
book there (044). The test is therefore a **capital-neutral sizer**: it changes stakes, not trade selection.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Does the burst sizer beat the width book on identical entries? (Priority: P1)

The researcher runs the model-free width book (w_free) and the same book with the burst sizer (stake up
on burst entries, down otherwise, capital-neutral) over the 15 walk-forward folds. The researcher gets a
pre-registered paired verdict: does sizing by the burst add return in both halves without adding risk?

**Why this priority**: this is the question 045 left open, and the only result that could make the lead
usable.

**Independent Test**: run both arms on the 15 folds and score them with the evaluation harness's paired
comparison. The verdict comes from this alone.

**Acceptance Scenarios**:

1. **Given** the pre-registration is committed before any arm is run, **When** both arms finish on all 15
   folds, **Then** a verdict (PASS / FAIL / INSTRUMENT_FAILED) is written by the pre-registered rule, with
   per-half pp, paired p-values and the risk verdict.
2. **Given** the sizer arm, **When** its trades are compared with w_free's, **Then** the entry sets match
   (same pair, same open bar) on ≥ 98% of trades, and the realised burst/non-burst stake ratio and burst
   share are reported.

---

### User Story 2 - Does it survive the instrument checks? (Priority: P1)

Before any result is read, the researcher confirms the sizer does what it claims: a neutral version is
byte-identical to w_free, the sizer actually changes stakes, and the burst flag in the backtest matches
045's offline flag.

**Why this priority**: past studies built theories on broken arms (oracle entering 2 bars early, inert
parameters). A verdict on an unverified arm is worthless.

**Independent Test**: run the neutral arm and the liveness checks on 2 folds before the full run.

**Acceptance Scenarios**:

1. **Given** the sizer with both multipliers set to 1, **When** run on 2 folds, **Then** its trade list
   and profit are byte-identical to w_free's.
2. **Given** the sizer arm, **When** stakes are read from its trades, **Then** burst entries have a higher
   stake than non-burst entries on ≥ 95% of the folds where both kinds exist.
3. **Given** 045's offline trade table, **When** the backtest's burst flag on the same trades is compared,
   **Then** they agree on ≥ 99%.

---

### User Story 3 - Placebo and the 2022 era (Priority: P2)

The researcher also runs a placebo sizer (the same stake rule on a seeded random flag at the same burst
share) and the 2022 era (E0) on the Y22 width book. This shows whether any gain comes from the burst, not
from re-sequencing, and whether the effect persists in a distant bear era.

**Why this priority**: the constitution requires persistence across distant eras (II). The placebo
separates the burst's value from the noise of re-weighting stakes.

**Independent Test**: run the placebo arm on the 15 folds and both real arms on E0.

**Acceptance Scenarios**:

1. **Given** the placebo arm, **When** scored against w_free, **Then** its result is reported next to the
   sizer's, and the sizer's paired gain must exceed the placebo's for a PASS.
2. **Given** E0, **When** both arms are run on the Y22 width book, **Then** the sizer's 2022 pp minus
   w_free's is reported. It must not be negative for a PASS (E0 is descriptive for the model, but this
   book is model-free on entry).

---

### User Story 4 - On top of the ARO sizer (Priority: P3, exploratory)

The researcher runs the burst multiplier on top of the ARO sizer (cs_free: ARO p_buy sizer on w_free's
entries) to see whether the burst adds to the current reference sizer or duplicates it.

**Why this priority**: cs_aro is the NNNC reference, so this is where a lead would eventually be used.
It is exploratory and not part of the verdict: post-model stake rules on cs_aro are exhausted (43 tried).

**Independent Test**: run the combined arm on 15 folds; report it against cs_free and against the burst
sizer alone.

**Acceptance Scenarios**:

1. **Given** the combined arm, **When** scored, **Then** the report gives its paired result against cs_free
   and the correlation between the ARO agree flag and the burst flag on the book's trades.

### Edge Cases

- **Folds with no burst entries for a pair, or a fold whose burst share differs a lot from the prior fold's.**
  The multipliers come from the earlier trades' burst share, so capital neutrality is approximate. Report the
  realised mean stake per fold against w_free's.
- **Wallet or liquidity cap binds on up-sized burst entries.** The control sizer realised ~1.6 of an
  intended 2.0 ratio. Report the realised ratio and the share of capped burst entries.
- **Re-sequencing changes the trade set.** A different stake changes free capital, so a few entries can
  differ. More than 2% different entries is an instrument failure (FR-008).
- **dymi_period undefined at the start of data** (the warm-up bars). Those entries get the non-burst stake
  and are counted.
- **Live warm-up.** The burst uses ≤ 15 bars of history, well inside the ~920-bar live buffer. State it,
  no action needed.
- **Fold 0 has no previous fold** to set the burst share. Use 045's E0 (2022) share, the era just before
  f00, fixed in the pre-registration.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The burst flag MUST be `dymi_period < 14` on the signal bar (the bar before entry), computed
  causally from the strategy's own dataframe. No 037 cache values are used at backtest time.
- **FR-002**: The sizer MUST multiply the width book's stake by `m_hi` on burst entries and `m_lo`
  otherwise, with `m_hi / m_lo = 2` (as in cs_aro) and `s·m_hi + (1−s)·m_lo = 1`. Here `s` is the burst
  share of all earlier width-book trades (045's 2022 trades plus the earlier folds, an expanding window).
- **FR-003**: The base book MUST be w_free (NNNC_W_FREE, model-free width book) on the 15 walk-forward
  folds, with entries, exits, guards and the trailing width cut unchanged. E0 2022 uses the Y22 width book
  (NNNC_W_FREE_Y22).
- **FR-004**: Arms: (a) w_free control, (b) burst sizer, (c) neutral sizer (m_hi = m_lo = 1), (d) placebo
  sizer (seeded random flag at share `s`, the same rule), (e) exploratory burst × cs_free. Arms (a), (b)
  and (d) run on all 15 folds; (c) on 2 folds; (b) and (a) on E0; (e) on 15 folds. (a) on the 15 folds is the recorded run.
- **FR-005**: The decision rule MUST be committed (a pre-registration file plus a git commit) before any
  arm other than the neutral arm is run. Every scoring step MUST refuse if it is not.
- **FR-006**: PASS requires all of:
  - (b) vs (a) passes the harness's standard sizer judgement (`judge_one`, as for cs_aro and cs_free:
    the gain positive in both the early and the late half, paired not WORSENED, risk not WORSENED);
  - in addition, the paired comparison over 15 folds is IMPROVED;
  - every half gain is ≥ 1 pp (otherwise INCONCLUSIVE, as in cs_free's small-margin rule);
  - (b)'s paired gain larger than (d)'s;
  - E0 (b) − (a) ≥ 0.
  Otherwise FAIL. If any instrument check fails, INSTRUMENT_FAILED.
- **FR-007**: Instrument checks MUST run first and be recorded:
  - (i) the neutral arm is byte-identical to w_free on 2 folds;
  - (ii) liveness: burst stake > non-burst stake;
  - (iii) burst-flag agreement with 045's offline flag ≥ 99% on matched trades.
- **FR-008**: The sizer arm's entries MUST match w_free's (pair, open bar) on ≥ 98% of trades. Otherwise
  INSTRUMENT_FAILED.
- **FR-009**: The report MUST give, per arm and half:
  - pp, trades, realised mean stake versus w_free, realised burst/non-burst stake ratio, burst share and
    capped burst entries;
  - per-trade profit of burst versus non-burst trades;
  - the same at 15 bp/side slippage.
- **FR-010**: The report MUST state the return correlation of the burst flag with `atr_pct_roll` and with
  the ARO agree flag on the book's trades (orthogonality, constitution IX).
- **FR-011**: No code under Framework/ may change. The sizer is a strategy-side class or mixin using the
  existing width-book stake hook. There is no pair-specific code. Re-keying NN models is not allowed (no
  `bot_start` override; a model-free book has no weights to re-key, but the cs_free arm does).
- **FR-012**: Execution realism: the backtests run under the existing liquidity cap and fee settings. Costs
  are reported as fee + 5 bp/side (net5) with 15 bp sensitivity. The 036 cost model re-statement is
  deferred until its gate opens.
- **FR-013**: Results MUST be reproducible: re-scoring from saved backtest results gives byte-identical
  verdict files.

### Key Entities

- **Burst flag**: per entry, `dymi_period[signal bar] < 14`.
- **Burst share s**: per fold, the burst fraction of all earlier width-book trades (expanding). It sets
  the multipliers.
- **Arm**: a strategy class plus fold set (control, sizer, neutral, placebo, exploratory combined).
- **Pre-registration**: the frozen rule (FR-002, FR-006, FR-007), fold-0 share, placebo seed, ratio 2.
- **Verdict**: PASS / FAIL / INSTRUMENT_FAILED, with per-half and E0 figures.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A verdict is produced by the pre-registered rule for the sizer against w_free over 15 folds
  plus E0, with no rule change after any arm's P&L is read.
- **SC-002**: All three instrument checks pass and are recorded before the verdict is computed.
- **SC-003**: Realised capital (mean stake per trade) of the sizer arm is within ±10% of w_free's in every
  half.
- **SC-004**: Re-scoring from the saved backtests reproduces the verdict files byte-identically.
- **SC-005**: The full run is sequential, one backtest at a time, and finishes in under 4 hours. It never
  runs alongside another heavy job or touches the live bots (pids 2661, 41849).

## Assumptions

- **Suspension.** NNNC/width-book work is suspended until the 036 cost gate opens (memory 11-08). This
  spec and its plan can be written now. The backtests (FR-004) wait for the gate or for the user's
  explicit go-ahead.
- **The w_free baseline** is the recorded NNNC_W_FREE run (57.37 pp, 981 trades on 15 folds). It is not
  re-run: the neutral arm (FR-007 i) shows that today's code reproduces it. E0's control (w_free on the Y22
  book) is run fresh with the arms.
- **Ratio 2 and capital neutrality** follow the control sizer (cs_aro: 1.333× / 0.667× at share 0.5). With
  s ≈ 0.27 that gives about 1.57× / 0.79×. One ratio only: no tuning (constitution VIII).
- **Evaluation:** the paired test, the early/late halves and the risk verdict are the existing evaluation
  harness's (evaluation/), as used for cs_aro and cs_hgb.
- **dymi_period is causal** (037 causality PASS; utils/DataframePopulator.py `calc_dymi_fast`). Freqtrade's
  lookahead analysis is run on the sizer class anyway (constitution V).
- **E0 is descriptive for the model**, but the width book's entries are model-free. E0 counts in the rule
  only as "not negative", as in 044.
- **This is a sizer study, not adoption.** A PASS makes the burst sizer a candidate for the width book /
  cs_aro once the cost model is fitted. Promotion is the user's call.
