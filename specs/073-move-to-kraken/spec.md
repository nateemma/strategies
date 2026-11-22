# Feature Specification: Move to Kraken (073)

**Feature Branch**: `develop` (solo repo; no feature branch)

**Created**: 2026-11-22

**Status**: Draft (rev 2, 2026-11-22: CPU-first execution order)

**Input**: User description: "Move to Kraken (073): a staged, evidence-gated migration of the NNNC research and trading stack from binance.us to Kraken spot (USD quotes), motivated by 072 ... Out of scope: real-money trading, account creation, API keys." (full text in the conversation of 2026-11-22; summarised in Context below)

## Context

072 (2026-11-22, commit eae9228a) ran NNNC_MLX with its frozen binance.us-trained fold models on Kraken's own 15m candles.
By its pre-registered rule the edge TRANSFERS, but behaviour differs materially from binance.us:

| | early (f00-f07) | late (f08-f14) |
|---|---|---|
| binance.us control, 0.10% fee | +11.15 %/yr | +8.54 %/yr |
| Kraken candles, 0.10% | +17.04 | +9.87 |
| Kraken, 0.26% (tier taker) | +12.90 | +4.43 |
| Kraken, 0.40% (base taker) | +9.68 | +0.21 |

Kraken: 528 vs 359 trades, stakes x1.3 (the candle-volume liquidity cap binds less), only ~19% entry overlap with the
control, late gross per trade 81 vs 151 bp. Every venue-specific conclusion of the project (costs, capacity, stake rules,
operating points tuned at a 0.10% fee, the cross-venue gap, stale-print fixes, the pair universe) was established on
binance.us and must be re-established, or retired, before Kraken is used for anything live. Findings about the
information content of OHLCV prices (forecasts, oracles, label discovery) are expected to transfer and are re-checked only
cheaply.

## Execution order (user 2026-11-22: "run whatever we can before needing to retrain"; GPU work queued after the active tasks)

Work is split by compute, not by story number:

- **Phase A - CPU now** (beside the m1 GPU job): Story 1 (data foundation, incl. forward extension, audit, Kraken
  candles for the wider candidate universe), Story 2 (frozen re-checks, done 2026-11-22, plus the per-tier / per-wallet
  re-read), Story 4a (fee-aware re-tune of post-model operating points on the FROZEN models: prediction-threshold share,
  take-profit band, maker-vs-taker entries), Story 5 items that need no retraining, Story 7a (local history store).
- **Phase B - GPU, queued** strictly after every chain active on 2026-11-22 (m1 matrix, 069, 068, 071): Story 3
  (Kraken-native fold models and books), Story 4b (re-tunes that need retraining: the gbb label threshold; re-confirm
  Story 4a's picks on native models), Story 7b models for the dry-run bot.
- **Phase C - time-gated**: Story 6 (cost model, opens after >= 4 weeks of Kraken depth, ~2026-12-20), Story 7c (dry-run
  bot and live-vs-backtest agreement).

## User Scenarios & Testing *(mandatory)*

The user is the project's researcher/operator. Each story is a stage with its own pre-registered gate; a later stage
starts only when its prerequisites have passed or been explicitly waived by the user.

### User Story 1 - Kraken data foundation (Priority: P1)

The researcher has Kraken 15m candles for every candidate pair over the full walk-forward span, a way to extend them
forward past the archive's end, a continuous record of Kraken's public order books, and an audit of how Kraken data
differs from binance.us data.

**Why this priority**: every other stage reads this data; it needs no GPU and is needed whether or not the move happens.

**Independent Test**: the audit report lists, per pair, coverage dates, missing-interval share, zero-volume share and a
stale-print comparison vs binance.us; the depth record shows one complete snapshot per pair per 15 minutes.

**Acceptance Scenarios**:

1. **Given** Kraken's official historical archive, **When** the candidate pairs are extracted, **Then** only those
   pairs' members are transferred, the archive itself is never stored, and each member's integrity check passes.
2. **Given** the archive ends on a fixed date, **When** a forward read needs later data, **Then** a documented
   extension path (quarterly archive file or public trade history) produces candles that agree with the archive on
   their overlap.
3. **Given** the depth recorder runs, **When** a book cannot be fetched, **Then** the gap is recorded as missing and the
   recorder continues.

---

### User Story 2 - Frozen-model re-checks on Kraken prices (Priority: P1)

The researcher learns how the project's reference books (the model-free width book, the cs_aro reference and the
all3k stake rule) behave on Kraken candles at Kraken fees, using existing models only, and whether cleaner Kraken data
makes any forward label more learnable.

**Why this priority**: cheap (CPU only, beside the running GPU job) and decides whether later stages are worth running.

**Independent Test**: each reference book has a per-half %/yr table at 0.10 / 0.26 / 0.40% per side next to its
binance.us control, plus the data-directory proof that it read Kraken data.

**Acceptance Scenarios**:

1. **Given** a reference book and its binance.us control, **When** both run on the same code, models and compute device,
   **Then** the report gives trades, gross per trade, net %/yr per half at each fee level, stake ratio and entry overlap.
2. **Given** an arm that changes only the candles, **When** its result is identical to the control trade-for-trade,
   **Then** it is declared VOID (instrument failure) and not read.
3. **Given** the label-discovery screen, **When** run on Kraken candles, **Then** achievable skill per label is reported
   beside the binance.us result with confidence intervals.
4. **Given** Kraken's volume-tiered fees, **When** a book is read, **Then** it is also read at the fee tier its own
   30-day traded volume would reach, at the $10k and $50k wallets, for taker and for maker entries (fee schedule
   recorded with its retrieval date).

---

### User Story 3 - Kraken-native models (Priority: P2)

The researcher retrains the reference fold models on Kraken candles and re-runs the reference books with them.

**Why this priority**: frozen binance.us models see a shifted feature distribution on Kraken; native models are the
fair test. Needs the GPU, so it waits for the current GPU job.

**Independent Test**: 15 fold models exist per reference strategy, trained only on Kraken data inside each fold's
purged training window; books re-run and compared with the frozen-model results of Story 2.

**Acceptance Scenarios**:

1. **Given** the GPU is free, **When** training runs, **Then** exactly one heavy job runs at a time and no live bot is
   touched.
2. **Given** Kraken pairs are quoted in USD, **When** models are trained, **Then** their identity is distinct from the
   binance.us models and no binance.us weights are overwritten.

---

### User Story 4 - Fee-aware re-tune and order type (Priority: P2; 4a CPU on frozen models, 4b after retraining)

The researcher re-tunes the cost-sensitive operating points for Kraken's ~80 bp round trip (vs ~20 bp) and measures
whether resting (maker) entries beat crossing (taker) entries once missed fills are counted.

**Why this priority**: 072's late half is wiped out by fees alone; the cheapest lever is trading less and better and
paying the maker fee.

**4a (Phase A, CPU, frozen models)**: prediction-threshold share, take-profit band, maker-vs-taker entries. **4b (Phase B,
GPU)**: the gbb label threshold (changes what the model is trained on) and re-confirmation of 4a's picks on native models.

**Independent Test**: a pre-registered, one-parameter-space-at-a-time re-tune on the early half, confirmed on the late
half; an order-type report with fill rate, missed-trade P&L and net per half.

**Acceptance Scenarios**:

1. **Given** the pre-registration, **When** a parameter is tuned, **Then** it is selected on early folds only and judged
   on late folds, and the rule (both halves pass) is applied unchanged.
2. **Given** maker entries, **When** a resting order would not have filled, **Then** the missed trade is counted
   (not assumed filled) using recorded Kraken books or a conservative candle-based fill rule.

---

### User Story 5 - Venue-specific findings re-established or retired (Priority: P3)

Each earlier finding whose mechanism is binance.us-specific is re-tested on Kraken and marked RE-ESTABLISHED, CHANGED or
RETIRED: the cross-venue gap sizer, stale-print fixes, the liquidity cap and stake-to-fillable-cap rule, volume-based
entry guards, and the pair-universe screen (on Kraken listings and liquidity).

**Why this priority**: prevents carrying binance.us artefacts into a Kraken deployment.

**Independent Test**: a findings register with one row per finding, its binance.us result, its Kraken result and status.

**Acceptance Scenarios**:

1. **Given** a finding, **When** its Kraken test completes, **Then** its status follows the finding's original
   pre-registered rule, not a new one.

---

### User Story 6 - Kraken cost model and capacity (Priority: P3)

After at least four weeks of Kraken depth, the researcher has per-pair cost vs stake, entry-moment cost and capacity
results (including a 50k wallet) for Kraken.

**Independent Test**: the same reports the project produced for binance.us, produced from Kraken depth.

**Acceptance Scenarios**:

1. **Given** fewer than four weeks or too few snapshots per pair, **When** the cost model is requested, **Then** it
   refuses and reports the date it will open.

---

### User Story 7 - Live readiness (dry-run) (Priority: P4; 7a history store CPU now, 7b models GPU, 7c dry-run after)

The operator runs a Kraken dry-run bot with the chosen strategy, with enough startup history, and compares its
behaviour with a backtest over the same period.

**Why this priority**: last; only after Stories 2-6 support it.

**Independent Test**: the dry-run bot starts with a full warm-up history, trades on paper, and its signals agree with a
backtest of the same window within a pre-registered tolerance.

**Acceptance Scenarios**:

1. **Given** Kraken's public candle endpoint returns only the most recent 720 bars, **When** the bot starts, **Then** it
   still has at least the strategy's required warm-up (~920 bars) from a local history store.
2. **Given** existing live bots, **When** the Kraken dry-run starts, **Then** it uses its own port, files and data and
   never stops, restarts or reads the state of the existing bots.

### Edge Cases

- A pair is missing from Kraken for part of the span (e.g. later listing): its folds have no trades on it and this is
  reported, never back-filled from another venue.
- No-trade 15m intervals (absent from Kraken's archive): filled as zero-volume bars at the previous close, matching the
  binance.us convention; the fill share is reported per pair.
- Archive and forward-extension data disagree on overlap: the forward path is not used until reconciled.
- A candle-only arm matches its control exactly: VOID (the config data-directory trap of 072).
- Kraken fee tiers change or a volume tier is not reached: results are always shown at the base fee as well.
- Compute contention with the GPU job: CPU-only stages must not slow the GPU job materially; if they do, they pause.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The system MUST provide Kraken 15m candles for every candidate pair from Kraken's official archive,
  transferring only the needed members, never storing the full archive, and verifying each member's integrity.
- **FR-002**: The system MUST provide a forward-extension path for Kraken candles past the archive's end and MUST check
  its agreement with the archive on an overlap before use.
- **FR-003**: The system MUST record Kraken's public order books (20 levels per side, every 15 minutes, read-only, no
  keys) for the candidate pairs, in the same record format as the binance.us depth record, recording failures as
  missing without stopping.
- **FR-004**: The system MUST produce a data audit per pair: coverage, missing-interval share, zero-volume share, and a
  stale-print comparison with binance.us over the common span.
- **FR-005**: The system MUST re-run each reference book (width book w_free_b150w, cs_aro, cs_aro_all3k) on Kraken
  candles with frozen models, with a same-code, same-device binance.us control, and report per half: trades, gross per
  trade, net %/yr at 0.10 / 0.26 / 0.40% per side plus a 2 bp half-spread, stake ratio and entry overlap.
- **FR-006**: Every arm that changes only the candles MUST prove it read the new data (logged data directory) and MUST
  be declared VOID if it matches its control trade-for-trade.
- **FR-007**: The system MUST run the label-discovery screen on Kraken candles and report achievable skill beside the
  binance.us result.
- **FR-008**: Kraken-native fold models MUST be trained only on Kraken data within each fold's purged training window,
  MUST NOT overwrite binance.us models, and MUST NOT start while another heavy GPU job runs.
- **FR-009**: Every stage MUST be pre-registered (committed) before its results are computed; anything seen before
  registration MUST be disclosed.
- **FR-010**: Re-tunes MUST select on the early half only, change one parameter space at a time, and be judged on both
  halves with the project's standard rule.
- **FR-011**: The order-type study MUST count missed maker fills as missed trades and report fill rate and the P&L of
  missed trades.
- **FR-012**: The system MUST maintain a findings register marking each binance.us-specific finding RE-ESTABLISHED,
  CHANGED or RETIRED on Kraken, using that finding's original rule.
- **FR-013**: The Kraken cost model MUST NOT be fitted before at least four weeks of Kraken depth with a minimum
  snapshot count per pair, and MUST report when it opens otherwise.
- **FR-014**: The live-readiness stage MUST supply at least the strategy's required warm-up history at bot start from
  a local store, and MUST run as a separate dry-run bot that never touches the existing live bots.
- **FR-015**: All results MUST be reported as %/yr per half (early f00-f07, late f08-f14) with the base-fee result
  always shown; no adoption without a passed pre-registered gate.
- **FR-016**: Existing configuration files MUST NOT be edited; Kraken settings live in new copies.
- **FR-017**: No pair-specific code or per-pair overrides; venue differences are handled structurally.
- **FR-018**: Work MUST run in the Phase A/B/C order above: everything that needs no retraining runs first on CPU
  beside the GPU job without slowing it materially; GPU work (training) MUST be queued to start only after every chain
  active on 2026-11-22 (m1 matrix, 069, 068, 071) has finished, one heavy job at a time.
- **FR-019**: Each book MUST also be read at the Kraken fee tier implied by its own 30-day traded volume, at $10k and
  $50k wallets, for taker and maker entries; the fee schedule used MUST be recorded with its retrieval date.
- **FR-020**: Phase A re-tunes on frozen models MUST be re-confirmed on Kraken-native models in Phase B before any
  adoption.

### Key Entities

- **Kraken candle set**: 15m OHLCV per pair, source (archive or forward extension), coverage, fill share, integrity
  hash.
- **Kraken depth record**: per pair per 15-minute boundary: bids, asks, mid, fetch time, missing flag.
- **Arm record**: a backtest of one book on one venue's candles with one model set: folds, trades, data directory used,
  fee levels read.
- **Findings register entry**: finding id, original rule, binance.us result, Kraken result, status.
- **Stage gate**: pre-registration commit, rule, reading, date.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 100% of candidate pairs have Kraken candles over the full walk-forward span (from each pair's listing),
  with integrity checks passing and per-pair fill share reported.
- **SC-002**: The Kraken depth record has >= 99% complete snapshots per pair per day once running.
- **SC-003**: All three reference books have a Kraken-vs-binance.us per-half table at three fee levels, each with the
  data-directory proof, within one working session of CPU time and without pausing the GPU job.
- **SC-004**: Each stage's verdict is traceable to a pre-registration commit that predates its results.
- **SC-005**: Every binance.us-specific finding listed in Story 5 has a status in the findings register.
- **SC-006**: A move to Kraken is recommended only if a book clears >10 %/yr net in BOTH halves (the project's
  worthwhile-return bar) at the fee tier its own 30-day traded volume reaches (restated 2026-11-22: Kraken's published base
  tier is 0.80% taker, not the 0.40% assumed when this was first written).
- **SC-007**: The Kraken dry-run bot starts with full warm-up history on 100% of restarts and its signals agree with a
  same-window backtest within the pre-registered tolerance.

## Assumptions

- Kraken spot with USD quotes; all 10 current pairs list on Kraken USD (USDT is available for only 7).
- Fees: base taker 0.40%, maker 0.25%, falling with 30-day volume (tier schedule to be confirmed from Kraken's published
  fee page at plan time); the 0.26% column of 072/073 is a sensitivity, representative only of books trading ~$50-100k per
  30 days.
- 2026-11-22 Story 2 result: all three reference books BELOW_BAR on Kraken at 0.40%; the late half fails at 0.40% for all
  three; cs_aro the most promising (beats binance.us on Kraken candles at equal fees in both halves).
- Kraken public market data (archive, order books, trade history) needs no account or keys.
- The walk-forward fold plan, eras and decision rules are the project's existing ones (15 folds, 2023-01 to 2026-09).
- The GPU job (the m1 matrix) runs for 2-4 more weeks; GPU stages queue behind it.
- Spec numbering follows the project's study number (073) rather than the next free spec number, to keep specs and
  studies aligned.
- Real-money trading, account creation and API keys are out of scope.
