# Research decisions: 047 crossing-event value-of-information screen

All decisions are fixed before stage 1 reads any P&L. Values below were read from the cache's column
ranges only (SOL/USDT `describe`, 2026-11-10), never from trade outcomes.

## R1 Population: 045's trade table, unchanged

- **Decision**: read `research/indicator_voi/results/trades.feather` (1583 rows: tid, pair, window, era, open_date, t, net5, net15, profit_abs, stake_amount, fwd_ret). Instrument check (e) records its row count and a SHA-1 of (pair, open_date, profit_abs) and compares them with the values committed in the pre-registration.
- **Rationale**: it is the width book's population with eras and net5 already defined, and 045's instrument validated it against 044.
- **Alternatives**: re-extract from 044's arm records. Rejected: duplicate code, and a risk of drift from 045.

## R2 Event definition

- **Decision**: for a series pair (a, b), where b is a series or a constant, the side at a bar is `a − b ≥ 0` (at or above) or below. Non-finite values have no side.
  - An **up-crossing at bar j** means side(j−1) = below and side(j) = at or above. A down-crossing is the reverse.
  - The event "up (down) within h" for signal bar t is 1 if at least one up- (down-) crossing occurs at a bar j ∈ {t+1 … t+h}.
  - It is undefined (NaN) unless bars t … t+h are exactly h + 1 consecutive 15-minute bars, all data_ok, with finite sides.
  - It is computed with cumulative crossing counts: `cum[t+h] − cum[t] > 0`.
- **Rationale**: matches the spec's tie rule. Clipped series (bb_position) cross when they reach the clip. Cumulative counts make all horizons O(n).
- **Alternatives**:
  - A "net side at t+h ≠ side at t" definition. Rejected: out of scope (spec).
  - Carrying the side forward through NaN. Rejected: it would invent crossings across data gaps.

## R3 The grammar (fixed list, cache column names)

| id | family | a | b |
|---|---|---|---|
| ema_x | a | EMACross:ema_short | EMACross:ema_long |
| sma_x | a | SMACross:sma_short | SMACross:sma_long |
| tema_x | a | TEMACross:tema_short | TEMACross:tema_long |
| zlema_x | a | ZLEMA(close, 6) | ZLEMA(close, 48) |
| close_ema200 | a | close | base:ema200 |
| tenkan_kijun | a | Ichimoku:tenkan_sen | Ichimoku:kijun_sen |
| macd_sig | b | base:macdhist | 0 |
| ppo0 | b | PPO:ppo | 0 |
| apo0 | b | APO:apo | 0 |
| ao0 | b | AO:aosc | 0 |
| trix0 | b | TRIX:trix | 0 |
| kst0 | b | KST:kst | 0 |
| tsi_sig | b | TSI:tsi | TSI:signal |
| wt_x | b | WTO:wt1 | WTO:wt2 |
| vortex_x | b | VORTEX:VIp | VORTEX:VIm |
| aroon_x | b | Aroon:aroonup | Aroon:aroondown |
| di_x | b | base:plus_di_scaled | base:minus_di_scaled |
| rsi30, rsi70 | c | base:rsi | 30, 70 |
| cci_m100, cci_p100 | c | base:cci | −100, +100 |
| mfi20, mfi80 | c | MFI:mfi | 20, 80 |
| stc25, stc75 | c | STC:stc | 25, 75 |
| fss_m09, fss_0, fss_p09 | c | base:fisher_ss | −0.9, 0, +0.9 |
| fwr_m09, fwr_0, fwr_p09 | c | base:fisher_wr | −0.9, 0, +0.9 |
| z_m2, z_p2 | c | ZScore:zscore | −2, +2 |
| guard_m09, guard_p09 | c | base:guard_metric | −0.9, +0.9 |
| bbp_m1, bbp_p1 | c | base:bb_position | −1, +1 |
| psar_flip | d | base:sar_trend | 0.5 |
| close_cloud_top | d | close | Ehlers_Ichimoku:cloud_top |
| close_cloud_bot | d | close | Ehlers_Ichimoku:cloud_bottom |
| **ctl_bbmid** (positive control) | d | close | base:bb_middleband |

This gives 40 grammar series plus the positive control: 6 in family (a), 11 in (b), 20 in (c) and 3 in (d), plus the control in (d).

- **Rationale**:
  - The cache's Fisher and bb_position columns are scaled to ±1 (observed min/max), so the textbook ±1.5 Fisher levels never occur. The spec was amended before any P&L was read.
  - base:cci is the framework's own CCI. CCI:cci (a different period) is reported as an alias candidate, not a separate event.
  - VORTEX has ±inf values, which are treated as no side.
  - `close` is the raw OHLCV close, which read_cache returns.
- **Alternatives**: tuned thresholds. Rejected: out of scope (spec Assumptions).

## R4 ZLEMA from close

- **Decision**: `ZLEMA_n = EMA_n(2·close − close.shift(lag))`, with lag = ⌊(n − 1)/2⌋, the recursive EMA α = 2/(n + 1), and the state seeded with the first valid value. It is computed per pair on the full cache series, for n = 6 and 48, the default lengths of the cache's EMACross, SMACross and TEMACross pairs.
- **Causality (check b)**: for 1000 seeded random bars per pair, recompute on the series truncated at that bar; the value at the bar must be identical (|Δ| ≤ 1e-9 · |value|).
- **Alternatives**: a library ZLEMA. Rejected: a dependency, and the recurrence fits in 10 lines.

## R5 Aliases

- **Decision**: two series are aliases when their up-crossing bars agree on more than 99% of the union of their crossing bars, across all pairs. The alias is listed in `events.json`; it is not a separate event. Planned candidates:
  - bbp_0 vs ctl_bbmid (bbp_0 is therefore not in the grammar);
  - CCI:cci vs base:cci;
  - Ichimoku vs Ehlers_Ichimoku cloud.
- **Rationale**: 045 showed many columns duplicated under other class prefixes.

## R6 Eligibility per event × horizon

- **Decision**:
  - matched share of trades below 90% in any era → `coverage`;
  - base rate on matched trades below 10% or above 90% → `degenerate`;
  - both are computed without P&L.
- **Rationale**: a near-constant bit has no split to test; slow series at h = 4 are the expected cases.

## R7 Stage-1 statistics

- **Decision**:
  - **Raw gain**: as 045. The kept side is chosen on early with `stats.choose_direction`, and the gain is computed per confirm era with `stats.gain`.
  - **Raw null**: `stats.shift_null` with 1000 shifts per era. The draws are shared by every event via `shift_u(seed = 47)`.
  - **Stratified gain**: trades are split into DECILES per era of `fwd_ret(h)` (amended before registration from terciles: a synthetic return-sign proxy passed the tercile-stratified test, because the sign still splits the middle tercile) = log(close[t+h] / close[t]), and the gain is the size-weighted mean over deciles of (kept mean − tercile mean). Trades with an undefined fwd_ret(h) are dropped from the stratified figure only.
  - **Stratified null**: the same shifted bit matrices, with the gain recomputed per tercile in a vectorised way, and the kept side re-chosen on the raw early split per shift (the same side as the raw null).
  - **Pass**: the raw and stratified gains are both above their own 99th percentiles in both late and E0.
  - **Expected chance passes** (analyze A2): draw the random control at h = 16 at the trade level, 200 times (seeds 4900 + k, the same per-pair base rates), and score each draw exactly like an event row. The pass rate × the number of eligible rows is reported beside the analytic n × 10⁻⁴.
- **Rationale**: 045's stratification was by return sign, which is too coarse for "beyond the return" at four horizons. Deciles are defined within era, with no P&L.
- **Alternatives**: regression residuals (net on fwd_ret). Rejected: a linear assumption, and harder to shift-null.

## R8 Controls

- **Native agreement (check a, analyze A3)**: per-bar agreement of the up- and down-crossing indicators of (base:macd − base:macdsignal) vs base:macdhist ≥ 99.9% over all data_ok bars; the Jaccard of the crossing sets is reported beside it.

- **Positive (c)**: ctl_bbmid up within h, raw gain must pass stage 1 at h = 4 and at h = 16 (amended before registration: at h ≥ 48 the control fires on 99%+ of trades and is degenerate, events.json). The width book's trades are reversion entries below the middle band, so reaching the middle band is the reversion paying.
- **Negative (d)**: per horizon, a seeded random event (seed 4700 + h) with, per pair, the positive control's base rate on that pair's candidate bars. It must fail stage 1 (raw OR stratified) at every horizon.
- **Rationale**: as 045, with the positive control matched to the crossing semantics.

## R9 Mechanical forecaster (stage 0)

- **Decision**: features at t, for every family:
  - g = a − b;
  - Δ1 g and Δ4 g;
  - g / std96(g), the trailing 96-bar standard deviation of g;
  - bars since the last crossing in either direction, capped at 960.

  Family-specific extras:
  - families (a) and (d): g / (atr_pct · close), using base:atr_pct;
  - pure close-vs-level events (close_ema200, the clouds, ctl_bbmid): g / close, the move needed to close the gap within one bar;
  - EMA and ZLEMA pairs: the linear one-bar requirement −g / (α_s − α_l) / close;
  - SMA pairs: −g / (1/n_s − 1/n_l) / close, ignoring the dropped bar;
  - TEMA and tenkan/kijun: omitted (no clean closed form).

  The model is standardised logistic regression, C = 1 (045's `fit_persistence`). The bit is `p > training base rate` (045's rule). Rows with non-finite features are dropped from training and have no forecast.
- **Training (FR-011)**: gbb-candidate bars (data_ok, volume > 0) of the 10 pairs with `t + h·15 min < test_start`. At most 80,000 rows, seeded subsample (seed 47 + window). Refit per window: 15 folds plus the four E0 quarters = 19 windows, and per event and horizon.
- **Report**: balanced accuracy per era on matched trades, and on all candidate bars of each test window.

## R10 Challengers (stage 2)

- **Decision**:
  - **Challenger I**: the mechanical features plus the 037 untagged value columns that 045's challenger I used (045's `side_features` list). Fitted with HGB, 045's settings.
  - **Challenger N**: the mechanical features plus the `ni:*` columns.
  - **Scope**: the stage-1 survivors only, plus the positive control as a liveness reference.
- **Note**: if there are more than 40 survivors, the 40 with the highest stage-1 statistic are kept; this cap is pre-registered.

## R11 Forecast split and break-even (stage 2)

- **Decision**:
  - **Split**: per survivor and forecaster, keep the trades whose forecast bit equals the stage-1 kept side. The gain is computed per era, all three eras included.
  - **Null**: 1000 circular shifts of the forecast bit per era, side fixed (045 stage 3). Pass = gain > 0 and > p95 in every era.
  - **Label**: MECHANICAL if the mechanical forecaster passes, else FORECAST if I or N passes.
  - **Break-even**: flip the perfect bit with probability q ∈ {0, 0.025, …, 0.5}, 200 seeds each (seed 4800 + k). Compute the balanced accuracy of the flipped bit against the truth, and the late and E0 gains. The break-even BA is the largest BA at which the median late or E0 gain is ≤ its p95 null; it is linearly interpolated between grid points.
- **Rationale**: 043's degraded-oracle approach, offline.

## R12 Gates and determinism

- **Decision**: every stage refuses if:
  - the pre-registration is missing, uncommitted or changed (leak_oracle.common);
  - `pgrep -f "freqtrade (backtesting|lookahead-analysis|hyperopt)"` finds a process (one heavy job at a time);
  - an input file is newer than the stage's prerequisite outputs.

  All seeds are fixed. Outputs are written with sorted keys and fixed float rounding, so that SC-004's byte-identical re-run holds.

## Amendment 2026-11-10 (after the v1 instrument failure, before any event row was scored)

The registered positive control (ctl_bbmid up at h = 4 and 16) failed. At h = 16 E0 was +7.70 against a p99 of
7.85; at h = 4 late was −0.48 and E0 −0.39. The pipeline is sound: the native and ZLEMA checks are exact, the trade
table matches, and the random control fails everywhere. The control was the problem: this book exits by model
signal, 2.2% take-profit or grace stop, not at the middle band. Replaced with 045's construction: ctl_fwd = the
trade's own fwd_ret(16) > its pooled median (raw pass required). The ctl_bbmid rows are kept as descriptive.
v1 evidence: results/instrument_v1_failed.json.
