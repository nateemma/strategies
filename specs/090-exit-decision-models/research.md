# Research: 090 exit-decision models

## R1. Which trades are decisions, and when is the decision made

- **Decision**: the decision trades are exactly 089's: base trades whose exit reason is the point's (TP:
  take_profit; TIME: unclog_12h, unclog_1d; CUT: trailing_stop_loss). Decision minute *t*:
  - TP and TIME: the minute of the MX post that produced the exit (088's convention: the post's 1-minute bar opens at
    *t*; facts may use bars with open ≤ *t*, i.e. closed by *t* + 60 s).
  - CUT: the stop's 1-minute bar opens at the trade's close time *c*; the stop triggers inside that bar, so facts may
    use bars with open < *c* only (the last closed bar is *c* − 1 min), plus the fact that the stop level was reached.
- **Rationale**: matches 089's matching and the way the backtest decides; the CUT rule avoids reading the stop bar's
  own close.
- **Alternatives**: using the stop bar's close for CUT (lookahead inside the minute; rejected).

## R2. Labels (pair-consistent)

- **Decision**: per base decision trade *i* matched to the rule-off trade: label = hold net − exit net − Σ base nets of
  same-fold same-pair base trades opening in [exit close, hold close) ("blocked"). Gains of a chooser are summed in time
  order per (fold, pair): a trade opening while an earlier held trade is still open is skipped. Holding exactly the
  trades with label > 0 reproduces 089's pair-consistent oracle (`xb._pair_consistent`), which is the label check.
- **Rationale**: 089 amendment 1 showed the per-trade oracle double-counts blocked re-entries.
- **Alternatives**: per-trade labels without blocking (overstates holding; rejected).

## R3. Facts at the decision minute

- **Decision** (fixed list, all from 1-minute bars up to the last allowed bar, and the trade record):
  - pair candles: return over 1, 5, 15, 60, 240 min; high/low range over 15 and 60 min;
  - BTC candles: return over 15, 60, 240 min, from BTC 15-minute bars that closed by the decision (Kraken BTC has
    no 1-minute file here; the live bot has 15-minute BTC too);
  - trade state: return since entry at the last bar's close, age in hours, best close since entry (as return), fall
    from that best, time-exit kind (12 h vs 24 h, TIME only), crash entry (signal bar flagged by 079's A1 flags),
    BTC regime (daily close of the previous day below its 200-day average).
- Groups for the restricted models: candle-only = the pair and BTC candle facts; state-only = the trade-state facts.
- **Rationale**: everything is computable by the live bot from its own candles and trade record; no trade-flow data
  (088 found it added little, and it was fetched only around posts).
- **Alternatives**: Kraken trade flow (only around 088 posts; not for CUT); order book (not recorded).

## R4. Splits

- **Decision**: expanding per-fold forward fits. Test folds: f00–f14 (early f00–f07, late f08–f14) and f15. For test
  fold *k* with test start *S_k* (from the fold plan), training = seed-1 decisions from 2022 and walk-forward folds
  whose outcome closed (max of exit close, hold close, blocked closes) before *S_k* − 10 days. A model is fitted only
  if training has ≥ 30 decisions with label > 0 and ≥ 30 with label ≤ 0; otherwise the fold follows the rule.
- **Rationale**: one 2022-only fit would leave CUT (48 decisions) below the minimum; expanding fits are forward-only
  and are what an arm would do.
- **Alternatives**: two fixed fits (2022 → early; 2022–24 → late); kept as a reported variant of the logistic model.

## R5. Models and the hold rule

- **Decision**: primary = standardised logistic regression (C = 1) on all facts predicting P(label > 0); hold iff
  P × mean(label | label > 0) + (1 − P) × mean(label | label ≤ 0) > 0, means from training labels as a share of
  stake. Reported: depth-3 tree (30 per leaf; hold iff leaf mean > 0), depth-2 tree, candle-only and state-only
  logistic, the two-fixed-fits logistic.
- **Rationale**: 088's form; fixed settings, no search (VIII).

## R6. Placebos and the PASS rule

- **Decision**: per fold, 10 random choosers holding the same share of that fold's decisions as the primary model:
  hold iff sha256('090|point|k|decision id') / 2^256 < share. PASS per point iff the primary's gain is > 0 in both
  halves AND beats ≥ 6 of 10 placebos in both halves (seed 1). Seed 2 decisions scored with the same seed-1 models
  are reported.
- Gain basis: points/yr = 100 × Σ $ gained / 10,000 / the half's years (`research.venue_kraken.tiers.YEARS`); f15 = %
  of the wallet over the fold.

## R7. Instrument (before any gain is read)

- Labels reproduce 089's pair-consistent bound per point, period and seed (≤ 0.01 point/yr).
- Every decision has a feature row or a listed reason; truncation test (rebuild with bars after the allowed bar
  removed) gives identical rows on ≥ 200 decisions per point; no training decision violates the embargo.
- The screen refuses unless the instrument passed and the pre-registration is committed and clean.
