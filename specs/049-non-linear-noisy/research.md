# Research decisions: 049

Literature references below are [Rn] in [literature.md](literature.md). The review's citations, apart from
Adams & MacKay and Cederburg et al., were written from recall, so treat them as pointers, not verified quotes.

## R1 Library (built, `utils/StateFilters.py`)

- **Decision**: forward recursions in numba on log price / log returns at a fixed scale, with a carried state
  and bars indexed by absolute time. A gap or NaN is a prediction-only step, capped at 96 steps and flagged.
  - **Filters**: local level, local trend, trend + accel; robust (Huber-inflated R past c = 2.5σ); adaptive
    (covariance-matching R, EMA b = 0.01, exposing SNR = q_level / R); IMM over trend / chop / turbulent;
    BOCPD (Normal-Gamma, hazard 1/960, Rmax 1000); Hamilton 2-state variance filter; TV beta; 2-regime
    stochastic-volatility particle filter (500 particles, counter-based splitmix64 random numbers, so the result
    is chunk-invariant and reproducible).
  - **Tests** (23, passing): chunked == batch; truncation-causal; local level == EMA at the steady-state gain;
    equal to `pykalman.filter`; rolling wrapper processes only new candles.
- **Why**: the old FBB_KalmanSIMD re-ran filter + smoother per bar on re-standardised windows ([R], practical
  notes §10: smoother is look-ahead, filter_update is the online path). The literature recommends filtered,
  never smoothed, regime probabilities [R8a–e], hence the Hamilton filter.
- **Excluded**: UKF/EKF (no non-linear state model with evidence; §7), EnKF (10 assets; TV beta covers the
  multi-asset idea), deep SSMs (§8: forecast metrics only).

## R2 Parameters: one fit per pair on 2021

- **Decision**: fit on 2021-01-01 → 2021-12-31 15m bars (every scored window starts ≥ 2022-01-01), by maximum
  likelihood (Nelder–Mead on log parameters, ≤ 300 evaluations).
  - **Trend family**: (q_level, q_vel, r). Level, accel, robust and adaptive variants are derived from the
    trend fit: level q = the trend's q_level; accel q_acc = q_vel × 1e-3.
  - **Markov-switching**: (var_low, var_high, p_ll, p_hh).
  - **IMM**: r and q_level from the trend fit; q_vel_trend = the trend's q_vel; q_vel_chop = 10 × q_vel;
    turbulence ×10.
  - **Particle filter**: μ_calm / μ_turb = log of the Markov-switching variances.
  - **BOCPD**: var0 = the 2021 return variance.
  - **TV beta**: r = OLS residual variance; q_beta = 1e-4 × the 2021 beta variance proxy (fixed ratio).
  - **Fallbacks**: if a fit fails to converge, pre-registered defaults are used and recorded.
  - **Pair coverage**: a pair is fitted only with ≥ 90 days of 2021 data: SOL, LTC, BCH, AAVE and BTC qualify.
    The others get the log-median of those fits, with no 2022 data used. XRP has ~2 weeks of 2021; ZEC, LINK
    and NEAR start January 2022; DOT has 31 days and AVAX 43.
- **Why**: one fit, before every window, avoids 190 fits and any test-window leakage. The adaptive and IMM
  variants carry the adaptivity.

### R2 amendment (2026-11-10, after the fits and before any screen statistic)

The 2021 MLE of the local-trend model drove r to 1e-12 … 1e-20 and q_vel to below 1e-26 for every qualifying
pair. Under the Gaussian model a 15-minute close has no separable observation noise and no persistent
velocity: the likelihood-optimal Kalman filter is the identity (no smoothing). This is a finding on claim 1:
the "noise" of the notes isn't Kalman measurement noise at this bar size, and smoothing is a tuning choice like
an EMA span.

The trend family is therefore tuned as a smoother:
- r = the pair's 2021 one-bar log-return variance;
- q_level = α² r / (1 − α), the steady-state gain of an EMA of span 16 (α = 2/17);
- q_vel = 10⁻³ q_level.

The MLE fits are kept in params.json as `trend_mle`. The Markov-switching fit is sensible (variance ratio ~10,
persistence 0.96–0.98 / 0.88–0.93) and is kept.

## R3 Runs and warm-up

- **Decision**: each filter runs once per pair over the full cache history with the 2021 parameters
  (`series.py`). The first 960 bars (10 days) of a pair, and the 96 bars after any gap longer than 16 bars (4 h), are warm-up:
  excluded from scoring. (The library bridges gaps with at most 96 prediction-only steps.)

## R4 Screen (a): whipsaw frontier (claim 1)

- **Families**: EMA (reference), KF level (equivalence check), KF trend level, robust trend level, adaptive
  trend level, IMM combined level, ZLEMA.
- **Grid**: every family uses the same nominal spans {4, 6, 8, 12, 16, 24, 32, 48}. For Kalman families,
  q = α² r / (1 − α) with α = 2/(span + 1) and r = the pair's 2021 return variance. No ramp-matching is needed,
  because the comparison is made at the EMA's MEASURED lags on each family's frontier.
- **Pair**: fast = level s, slow = level 8 s (the 6/48 ratio).
- **Reference**: centred (two-sided) SMA pair with the same spans. This is evaluation-only.
- **Lag**: median of (family crossing bar − nearest same-direction reference crossing bar within ±96), over
  matched crossings.
- **False crossing**: a crossing that reverses within 16 bars.
- **Data**: 10 pairs, bars 2022-01-01 → 2026-09-06, per era by bar date (E0 = 2022, early = 2023–2024-12-20,
  late after).
- **Pass (claim 1 holds for a family)**: at the lags of the EMA pairs s ∈ {6, 12, 24}, the family's false-crossing
  rate, linearly interpolated on its frontier, is ≥ 10% (relative) below the EMA's in every era.
- **Why**: [R1–R4]: Kalman ≈ EMA or Holt; the whipsaw–lag trade-off is the right test.

## R5 Screen (b): projected crossings (claim 2)

- **Decision**: for each 047 eligible row (series a − b, direction, h), standardise the gap series by its causal
  EWM standard deviation (span 960, min 96; scale-free, no fit) and run a trend + accel KF (span-8 tuning,
  q_vel = 1e-2 q, q_acc = 1e-4 q, r = 1). Project g(t+k) = level + k·vel + ½k²·acc for k = 1…h; the predicted
  event is a crossing in that direction within h.
  - **Scoring**: BA per era on the book's trades, beside 047's mechanical BA (stage0.json).
  - **047's survivor (fwr_p09|up|48)**: 047's forecast-split rule (gain > 0 and > p95 in every era), and the
    projection's BA against 047's break-even 0.666.
- **Pass (claim 2 holds)**: the projection's BA exceeds 047's mechanical BA on ≥ 60% of rows in every era, AND
  the survivor's forecast split passes.

## R6 Screen (c): present-state quantities (sizer leads)

- **Quantities at the signal bar**:
  - trend velocity_z;
  - accel sign × |accel| z;
  - NIS EMA16 (trend filter);
  - signed innovation z (innov / √S);
  - adaptive SNR;
  - IMM p_trend and p_turbulent;
  - BOCPD p_short_run and log expected run length;
  - Markov-switching p_high_var;
  - particle filter p_turbulent;
  - beta to BTC;
  - residual z EMA16 (relative weakness);
  - BTC versions of velocity_z and p_high_var (market state).
- **Baselines**, scored identically: base:atr_pct_roll, and the dymi burst (dymi_period < 14).
- **Bit**: value > pooled median over matched trades.
- **Rule**: 047 stage 1. Kept side on early; raw and decile-stratified gains (strata = the trade's own
  fwd_ret(24)) > p99 in late and E0; 1000 shifts, seed 49.
- **Controls**: ctl_fwd24 (raw pass required); a random 50% bit (must fail).
- **Reported**: Spearman with atr_pct_roll and with the burst on matched trades. The stratified gain within
  burst / non-burst is shown as "beyond dymi" (descriptive).
- **Why**: [§5, (a)]: NIS is plausible but must not merely duplicate volatility.

## R7 Screen (d): bear gates (claim 3)

- **Gates** (state at the signal bar; ON = keep the trade):
  - G1 BTC trend velocity_z > 0;
  - G2 BTC velocity_z > −1;
  - G3 breadth: median velocity_z over the 10 pairs > 0;
  - G4 BTC Markov-switching p_high_var < 0.5;
  - G5 BTC IMM p_turbulent < 0.5;
  - G6 own-pair velocity_z > −1.
- **Baselines**: B1 BTC atr_pct_roll < its 2021 median; B2 BTC close ≥ 0.9 × its 30-day max (drawdown gate).
- **Rule**: 045 stage 3 with the side fixed to ON. The kept trades' gain over the era's book per trade is > 0
  and > p95 of 1000 circular shifts, in every era. Report kept share, the 2022 loss avoided (USDT) and the
  2023–26 gain forgone. A gate is only a CANDIDATE if it passes AND beats both baselines' E0 gain.
- **Why**: [§2, §3 (b)1]: test against a plain volatility / drawdown gate. The usable part of regime filters is
  usually the volatility state.

## R8 Visualization

- **Decision**: `StateFilters/SF_FilterPlot.py`, a plot-only IStrategy, runs every filter through
  `StateFilters.Rolling` with `research/nonlinear_noisy/results/params.json` (defaults if absent).
  - **Main**: close; KF trend level; EMA(6) / EMA(48) on raw vs on KF level, with crossing markers.
  - **Panels**: velocity ± 2σ; MACD raw vs MACD on KF level, plus the projected-crossing marker (from R5's
    projection, h = 16); IMM probabilities; NIS EMA16 and innovation z; BOCPD p_short_run; Markov-switching
    p_high_var and particle-filter p_turbulent; beta and residual z.
  - **No entries**; it only plots.
  - **Frontier page**: `research/nonlinear_noisy/frontier.html` (plotly), from screen (a)'s curves.

## R9 Verdict

- **Outcome**: INSTRUMENT_FAILED (a control or a library test fails) / NO_CANDIDATE / CANDIDATES. Candidates are
  labelled SIZER (c), GATE (d) or SIGNAL (b, or (a) with a P&L effect: none is scored here). The verdict also
  answers claims 1–3 (holds / does not hold, with numbers).
