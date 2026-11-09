# Research decisions — 045 indicator value-of-information screen

## R0 — Population: 044's off-arm trades
- **Decision**: the 1583 trades of 044's `wx_off` / `wx_off_e0` records (`research.width_oracle.cells.trades("off")`).
- **Rationale**: off == `w_free` on all 15 folds (044 instrument check), and the E0 quarters already exist; no backtest needed. All 10 traded pairs are in the 037 cache.
- **Alternatives**: re-running the width book — unnecessary; other books — the user asked about the width book.

## R1 — Alignment: signal bar and 24 bars ahead
- **Decision**: t = open_date − 15 min; future = the cache row 24 rows later on the same pair. Probe: the cache grid is contiguous (every t+24 row is exactly 24 bars later on 17,944 census candidates) and log(bw[t+24]/bw[t]) from the cache agrees with the 044 census r to 1e-4 on 99.5% of candidates, bit agreement 99.994%.
- **Rationale**: same convention as 044's descriptive split; the agreement is itself instrument check (a).

## R2 — Bit and threshold
- **Decision**: change Δ = c[t+24] − c[t]; bit = Δ > median(Δ over all matched trades, pooled over eras). Minority share < 0.20 → `degenerate`; matched share < 0.90 in any era → `coverage`.
- **Rationale**: no P&L in the threshold; a median split makes every column a halving filter, comparable across columns. Rank-based, so scale is irrelevant.
- **Alternatives**: future level instead of change — dominated by persistence (the current level already "knows" most of the future level); a ratio — undefined for signed columns.

## R3 — Stage-1 statistic and direction
- **Decision**: d chosen on early = argmax over bit value of mean net5; gain_e = mean(net5 | bit = d, era e) − mean(net5 | era e) for e ∈ {late, E0}. Pass iff gain_late > null_p99_late and gain_E0 > null_p99_E0.
- **Rationale**: per-trade, not "net > off" (044 structural finding: a halving filter cannot beat a book whose halves both profit). Choosing d on one era and confirming on two others is a holdout against direction-fitting.
- **Alternatives**: choose d on all eras — selection; capital-matched net — needs re-sequencing, i.e. a backtest.

## R4 — Null: per-column circular shift within era
- **Decision**: for each column, 1000 shifts s ~ U{1, n_e − 1} per era (seed 45, same shifts for every column), applied to the bit over the era's trades sorted by (open_date, pair); the direction is re-chosen on the shifted early bits; null percentiles per confirm era.
- **Rationale**: keeps the bit's clustering and the P&L's clustering, breaks their alignment. iid permutation would understate the variance of clustered bits.
- **Multiplicity**: with ≈ 637 columns and two independent p99 confirmations the expected false passes ≈ 637 × 1e-4 ≈ 0.06; correlated columns make it lumpier, not larger in expectation. Reported.

## R5 — Instrument checks
- (a) bit from the cache vs census sink bit (r > log k) on matched candidates ≥ 99%.
- (b) 044 descriptive split from cache bits: n within 2 per half, net5 within 1% per half (044 used the census r; small float differences, R1).
- (c) positive control: Δ = log close[t+24] − log close[t] (the trade's own forward return) must pass stage 1. If it fails, the screen has no power and nothing is read.
- (d) placebo: a seeded N(0,1) column per bar (seed 4500 + pair index) must fail stage 1.
- Failure of any → INSTRUMENT_FAILED.

## R6 — Diagnostics
- Return-proxy: Spearman(Δ, forward 24-bar log return) over matched trades. Columns whose value is mostly the trade's own price path will rank high in stage 1 and fail stage 2 (038: direction is unforecastable), so the report shows this beside every stage-1 row.
- Stratified gain: within each sign of forward return, the gain of the bit = d half over the stratum's mean, averaged with stratum weights — "value beyond direction" (descriptive).

## R7 — Stage-2 forecasters
- **Training rows**: tradeable gbb candidates (data_ok, volume > 0, base:gbb_candidate) on the 10 pairs, 2021-01-01 → test_start, with t + 24 bars < test_start; label = (Δ > the stage-1 threshold). Seeded subsample to ≤ 80,000 rows (seed 45) per fit.
- **Persistence P**: logistic (C = 1.0, standardised on training rows) on [c[t], c[t] − c[t−24]]; NaN rows dropped.
- **Challenger I**: HGB (max_iter 200, learning_rate 0.1, no early stopping, random_state 45) on P's features + the 037 value columns tagged `indicator`, excluding `ni:*`.
- **Challenger N**: same HGB on P's features + the 21 `ni:*` columns (NaN handled natively).
- **Prediction**: bit_hat = p > the training base rate. BA per era on that era's matched trades.
- **Selection for I/N**: stage-1 survivors ∪ top 20 eligible by min over {late, E0} of the gain's percentile rank within its null (ties → higher mean gain). Controls excluded from the top 20.
- **Rationale**: persistence is the baseline (044 lesson); HGB matches 037's best model; the subsample keeps fits ≈ 5 s.

## R8 — Stage 3
- For each survivor × forecaster: kept = trades with bit_hat = d; gain_e = mean(net5 | kept, e) − mean(net5 | e) for all three eras; null = 1000 circular shifts of bit_hat within era (direction fixed); CANDIDATE iff some forecaster has gain_e > max(0, null_p95_e) in every era.
- **Rationale**: the realised value of an achievable forecast, offline. Re-sequencing is ignored (stated).

## R9 — Windows and eras
- 044's windows: y22_f00..f03 (E0), f00..f07 (early), f08..f14 (late); test ranges from the plans 044 used.

## R10 — Verdict
- INSTRUMENT_FAILED if any check fails; else CANDIDATES(list) if any column passes stage 3; else NO_CANDIDATE. Each top column's stop stage (S1/S3) and its stage-2 skill beyond persistence are reported.
