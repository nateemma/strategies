# Research: Kraken exit post-or-take model

## R1. Source of signed trade flow

- **Decision**: Kraken public `Trades` endpoint (`/0/public/Trades`, no keys), paged by its own `last` cursor in
  nanoseconds, as `research/venue_kraken/forward.py` already does. Each row is
  `[price, volume, time, side, ordertype, misc, trade_id]`; `side` is the taker's side (`b` = buyer-initiated,
  `s` = seller-initiated); `ordertype` is the taker's order type (`m` market, `l` limit). Probed 2026-12-20 for NEARUSD
  2024-04-13: historical rows include both fields.
- **Rationale**: the only historical source with the aggressor side; free; the same call works live.
- **Alternatives**: Kraken's downloadable trade archive (time, price, volume only, no side) — rejected; the existing
  `trades/*.parquet` (from 2026-09, side dropped) — re-fetched with side; tick-rule signing from prices — kept as a
  fallback feature only if side is missing (not expected).

## R2. Window size and call budget

- **Decision**: per decision, trades from decision minute − 30 min to + 15 min (the label horizon is the 15-minute
  rest; the +15 part is used only for verification and the label check, never for features). One page holds 1,000
  trades; busy pairs need a few pages. ≈ 1,700 windows × ≈ 2–4 calls at ≤ 1 call/s ≈ 1–2 hours. Resumable: one file per
  window; a window is complete when the cursor passes its end.
- **Rationale**: 30 minutes covers the 15-minute feature span with margin; fetching only windows avoids paging years
  of history (≈ 10 GB for all pairs since 2022).
- **Alternatives**: full history — rejected (days of calls); 1-minute bars' volume only — has no side.

## R3. Pair mapping and verification bars

- **Decision**: decisions are on `<SYM>/USDT` (the project renames Kraken USD markets); windows come from `<SYM>USD`.
  Verify against `user_data/data/kraken_priced/<SYM>_USDT-1m.feather` (archive, to 2026-09-30) and
  `user_data/data/kraken_f15/<SYM>_USDT-1m.feather` (f15) on minutes with volume > 0: OHLC equal (relative 1e-6),
  volume within 1 %. Zero-volume bars in the feathers are forward-filled and are skipped.
- **Rationale**: the same check accepted the forward 15m bars in 073 A3.

## R4. Decision boundary (no lookahead)

- **Decision**: the backtest decides on the 1-minute candle whose open time is the post's `time` and posts relative
  to its close, so the decision happens at `time + 60 s`. Features use trades with timestamp `< time + 60 s`. Test:
  rebuild every feature row from the window with all trades at or after `time + 60 s` removed and require identical
  values.

## R5. Decisions and labels

- **Decision**: one decision per custom exit that had a real order: the post whose time equals the fill's
  `order_time`, or the fallback's `post_time` (as `mx._diag`). Outcome: maker fill → price = post price, fee = maker,
  no spread; fallback → fill price, taker fee + 2 bp; the 087 same-price case → taker. Take counterfactual: close,
  taker fee + 2 bp. Saving of take over post in bp = `(close·(1 − f_t − s) − outcome_net) / close`; dollars = bp ×
  exit value (amount × close). Fees per trade from `tiers.with_tiers` (book-volume tiers, as 086). Posts replaced by a
  stop/ROI exit are excluded and counted.
- **Reconciliation check**: summing (take − post) dollars over fallbacks must equal 829ceb69's bound within 1 % on
  each half (the bound used price only; fees on fallbacks are equal both ways, so they must agree).
- **Seeds**: seed 1 decisions drive the screen; seed 2 is re-labelled and reported.

## R6. Features (fixed, small)

- **Decision**: from trades before the boundary: signed volume balance `(buy − sell) / (buy + sell)` over the last
  1, 5 and 15 minutes (0 when no trades); log trade count over 5 minutes; realised volatility of 1-minute log returns
  over 15 minutes (from print-built 1-minute closes); the decision minute's return (close/open − 1); post distance
  in bp (`(post − close)/close`); exit reason as two flags (take_profit, unclog/max_hold). 9 numbers.
- **Candle-only placebo** uses only: decision-minute return, decision-minute range (high/low − 1), 5-minute return,
  post distance, exit-reason flags — all derivable from the 1-minute bars.

## R7. Models, splits, decision rule

- **Decision**: (a) logistic regression (L2, C = 1, standardised inputs, scaler fitted on the training split only);
  (b) decision tree depth 3, min 30 decisions per leaf. Both predict P(fallback). Expected saving of take =
  P·mean_saving(fallback) + (1 − P)·mean_saving(fill), the two means from the training split; take if > 0.
  Splits (time-ordered, expanding — constitution XI): fit 2022 → test 2023–24; fit 2022 + 2023–24 → test 2025–26;
  fit 2022 + walk-forward → test f15 (reported). Primary model fixed in the pre-registration: logistic regression
  (the tree is reported). Training rows come from the MX runs of their own period (2022 from the 2022 runs): the
  decision is about execution, so posts from any run are valid history.
- **Rationale**: 174 walk-forward fallbacks (+106 in 2022) support only a few parameters; the decision rule uses
  money directly (constitution III).
- **Alternatives**: gradient boosting, NN — rejected at this sample size; direct regression of saving — noisier
  (heavy-tailed fallback losses).

## R8. Pass threshold and placebos

- **Decision** (fixed in the pre-registration before the screen): PASS iff, for the primary model, (1) the saving in
  points/yr is ≥ 0.14 on 2023–24 and ≥ 0.38 on 2025–26 (10 % of the 829ceb69 bound), (2) it beats the candle-only
  placebo and all 10 random placebos (same take share, deterministic hash seeds) in both walk-forward halves.
  Otherwise STOP. f15 (about 90 decisions) is reported only.
- **Points/yr**: dollars saved / 10,000 wallet / period years × 100 (period years from `tiers.YEARS`); f15 as a
  percent of the wallet over its 90 days.

## R9. Live path (outline, Phase D)

- **Decision**: at the exit decision, one REST call for trades since now − 30 min (the same endpoint), features as R6;
  if the call fails, returns nothing for > 120 s, or the newest trade is older than 120 s while the 1-minute candle
  shows volume, post (MX). Parity: rebuild features for recorded windows from a second independent fetch and from the
  live code path; ≥ 99 % equal within 1e-9.
