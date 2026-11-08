# NNNC first uses: rate cap and GARCH

Registered in [nnnc_first_uses.json](nnnc_first_uses.json) before running. Screens are not verdicts. All gains are pp against the control, early (f00-f07) / late (f08-f14). Line numbers are in [screening_log.jsonl](screening_log.jsonl).

**Result: nothing passes, and nothing is sent to confirmation.**

## Rate cap on NNNC

| Arm | Seed 1 | Seed 2 | Outcome |
|---|---|---|---|
| `rate_cap` on `wf_aro_g24` (line 12) | -9.24 / +1.04 | -6.57 / -4.68 | FAIL |
| `rate_cap_agree` on `cs_aro` (line 13) | -3.60 / +0.20 | -3.60 / -0.70 | FAIL |

**Freqtrade arm `wf_aro_rc`, seed 1:** 41.7 pp vs control 50.0, FAIL on rule (-9.29 / +1.04). This closes the gap in the cap's rating: until now it came from NNMT only.

| Check against the screen | Result | Frozen tolerance |
|---|---|---|
| Trade match | 99.9% | at least 98% |
| Largest fold wallet difference | 0.07 pp | 0.5 pp |
| Early gain, screen vs freqtrade | -9.24 vs -9.29 | within 2.32 |
| Late gain, screen vs freqtrade | +1.04 vs +1.04 | within 1.00 |

**Descriptive 2022 (`y22aro_rc`, seed 1, model trained on 2023-26):** -18.0 pp vs control -7.6. On NNMT the cap gained +24.1 on seed 1. Trades fall from 361 to 206, but f01 (-5.0 to -11.9) and f03 (-2.0 to -4.6) lose more; the cause was not diagnosed.

## GARCH on cs_aro

Correlation first ([garch_corr.json](garch_corr.json), per-pair ranks, median over folds, all bars):

| Feature | atr_pct_roll | bb_width | volreg |
|---|---|---|---|
| `vol_ratio` | 0.69 | 0.68 | 0.53 |
| `shock` | 0.00 | 0.01 | 0.00 |
| `asym` | -0.04 | -0.02 | -0.01 |

GJR asymmetry is small: median gamma 0.015. Persistence: median 0.996, and 22 of 147 fits at or above 1.

**Forecast test** ([garch_forecast.json](garch_forecast.json), rank correlation with realised variance, mean over 15 folds):

| Horizon | All bars: GARCH / ATR / rolling | Entry rows: GARCH / ATR / rolling |
|---|---|---|
| 1 h | 0.62 / 0.41 / 0.59 | 0.49 / 0.34 / 0.49 |
| 6 h | 0.73 / 0.49 / 0.73 | 0.57 / 0.45 / 0.61 |
| 24 h | 0.75 / 0.50 / 0.76 | 0.51 / 0.45 / 0.60 |

GARCH forecasts realised volatility better than `atr_pct_roll` on every fold at every horizon on all bars (QLIKE), but only about level with a 24 h rolling measure: slightly ahead on all bars' QLIKE, and behind on entry-row ranks at 6 h and 24 h. The mean QLIKE gap to ATR (2.8 to 5.3) is mostly a few near-zero ATR bars: the median gap was about 0.5-0.6 on the two folds checked (f03, f12), so use the ranks.

**Gates, seed 1 / seed 2.** Entries are model-free, so the seeds differ only through the sizer: they are not independent evidence for a gate. Round 2 was chosen after round 1 was seen.

| Rule | Round 1 cuts (all bars) | Round 2 cuts (book's tail entries) |
|---|---|---|
| `shock` low | -11.73 / -11.10, -11.69 / -9.64 | -11.24 / -11.43, -11.51 / -10.21 |
| `shock` high | -0.46 / -2.57, -0.19 / -2.16 | -0.72 / -2.49, -0.39 / -2.25 |
| `vol_ratio` high | removes 86% of signals | -18.39 / -13.62, -17.10 / -12.24 |
| `vol_ratio` low | INERT, 2 signals | -0.77 / -12.59, -0.65 / -12.60 |
| `asym` high | -19.69 / -19.99, -19.12 / -18.60 | -12.80 / -13.95, -12.35 / -13.80 |
| `asym` low | -5.54 / +1.43, -6.05 / +2.12 | -8.49 / +0.77, -7.97 / +1.12 |
| `persistence` high | -25.51 / -15.47, -23.89 / -16.04 | n/a |
| `persistence` low | -13.99 / -3.73, -14.00 / -2.28 | n/a |

**Sizer and exits**, all FAIL:

| Rule | Seed 1 | Seed 2 | ATR bar, seed 1 / seed 2 |
|---|---|---|---|
| `vol_sizer` garch | -3.64 / -6.90 | -4.31 / -6.68 | -2.80 / -4.29, -1.64 / -5.47 |
| `garch_exit` stop only | -0.02 / +0.12 | -0.02 / +0.12 | control |
| `garch_exit` k 2.897 | +0.28 / -4.22 | +0.27 / -4.60 | -4.43 / +2.46, -4.25 / +1.90 |

The stop-only arm barely moves because the stop is clamped to 4-6% and holds off for the 24 h grace.

## What this does and does not say

- No tail of these features was found where the width book's entries lose: every veto gave up gain in at least one half. Vetoing large falling bars (`shock` low) costs about 22 pp, and sizing against volatility loses too. A better forecast did not become a better book here.
- These are gates, one sizer shape and one exit swap at fixed values; they do not rule out other uses of a volatility forecast.
- `persistence` here is one value per pair and fold, so these rows do not test whether stability changes over time. See the open item.

## Round 4: stability over time (rolling poles)

Registered before anything was computed (`nnnc_first_uses.json` round_4, with the user's research as an amendment). Code: `garch_pole.py`; results: `garch_pole.json`, cuts `garch_pole_cuts.json`.

Two poles, each from the 30 days before the bar only:

- **Price pole** (the user's research, primary): AR(1) with intercept on log close, on every bar with volume. It is ranked by the Dickey-Fuller statistic `(phi - 1) / se`, since raw phi sits near 1 (median 0.9975). Checked against a direct regression to 1e-11, and it recovers known poles on synthetic series (0.9, 0.99, 1.0).
- **Variance pole**: GJR-GARCH(1,1) refitted daily, `alpha + gamma / 2 + beta`. Median 0.975, and 4.4% of bars are at or above 1. There is no pole on 7% of bars (thin windows or no convergence).

**Test A, blow-ups** (z = log of the next 96 bars' squared returns over the last 96; median per fold within each half):

| | early | late |
|---|---|---|
| reversion with z (comparator) | +0.47 | +0.45 |
| price df with z | -0.05 | -0.01 |
| price df with z, after reversion | **+0.09** | **+0.12** (13 of 15 folds > 0) |
| variance pole with z, after reversion | -0.01 | -0.03 |

- **Variance pole and blow-ups:** blow-ups get more frequent as the variance pole rises, from 12.6% below 0.95 to 18.6% at or above 1 early, and 9.5% to 15.2% late. But that is the same information as volatility being below its 30-day mean, so nothing is left after reversion.
- **Price pole and crashes:** the price pole's explosive side (df >= 0) has fewer crashes than the base rate, 1.2% and 0.7% against 2.8% and 2.9%. Over 30 days, an explosive estimate means a strong uptrend.

**Test B, cs_aro's trades** (Spearman with profit_ratio; loss rate in the top fifth vs the rest):

| Measure | early | late |
|---|---|---|
| price df | +0.02 (16% / 13%) | +0.13 (17% / 23%) |
| variance pole | +0.08 (14% / 14%) | +0.03 (17% / 23%) |
| atr_pct_roll | +0.21 (13% / 14%) | +0.28 (13% / 23%) |
| rolling (last 96 bars) | **+0.35** (6% / 16%) | **+0.29** (11% / 24%) |

**Pass to rules:** the price pole passed test A, so both tails were screened as vetoes (direction recorded before the screens). Both FAIL:

| Rule | Seed 1 | Seed 2 | Removed |
|---|---|---|---|
| `price_pole_gate` high | -6.19 / -6.94 | -4.90 / -5.07 | 1,710 of 10,639 |
| `price_pole_gate` low | -6.14 / -2.77 | -5.63 / -2.76 | 2,267 of 10,639 |

The variance pole did not pass either test, so no rule was built for it. `--rules-tried` is now 25.

- **Asymmetry** (the daily fits): median gamma 0.024 against alpha 0.074. A fall moves next-bar variance about 1.3 times as much as an equal rise. Gamma is about zero or negative in a third of 30-day windows. EGARCH was not run.

**What this says:**
- The price pole carries volatility information that the reversion ratio does not, in both halves, but it is small (about +0.1).
- As a veto on this book it costs gain on both sides, like every other veto so far.
- High-volatility entries are this book's best trades on every measure. That is why the vetoes and the inverse-volatility sizer lose.

## Round 5: stake and exits with the rolling measure

Registered before the screens (`nnnc_first_uses.json` round_5). It is not blind: its direction comes from round 4's test B on these same test windows. `rolling vol` is the root mean squared return of the last 96 bars with volume; its references are in `rolling_refs.json`. Book: cs_aro.

| Rule | Seed 1 | Seed 2 | Outcome |
|---|---|---|---|
| `rolling_sizer` (more stake at higher vol, clip 0.5-1.5, mean 1 on tail entries) | -0.18 / **+6.62**, IMPROVED | -0.48 / **+6.01**, IMPROVED | FAIL (early gain only) |
| `rolling_exit` stop only | +0.11 / +0.10 | +0.11 / +0.10 | PASS, but inert: 4 of 931 trades change, all stops |
| `rolling_exit` k 2.897 | -4.28 / +1.95 | -3.77 / +1.49 | FAIL; ATR take-profit bar: -4.43 / +2.46, -4.25 / +1.90 |

- **Sizer:** stake with volatility misses the early half by a fraction of a point on both seeds, while the late half gains about 6 pp. It is a near-miss, with no change after the result. The opposite sizer (round 3) lost both halves.
- **Exits:** the stop rarely binds (clamped 4-6%, after a 24 h grace), so swapping the measure there does almost nothing. In the take-profit, the rolling measure does about as well as ATR, not better.
- `--rules-tried` = 28. A screen PASS is provisional; the stop-only arm's effect is too small to be worth a freqtrade run.

### Round 5 confirmation: `rolling_sizer` in freqtrade

Pre-registered as `round_5.confirmation`. The class is `NNNC_CS_ARO_RV` (`NNNC/_rolling_sizer.py`), with the same model key as cs_aro; nothing trained. Seed 3 was replaced by the forward window, with the user's agreement.

| Window | Arm | Control | Arm - control |
|---|---|---|---|
| **Forward** 2026-09-07 to 11-05 (f14 frozen, 72 trades each) | +1.42 | +1.37 | +0.05 |
| **15 folds** (`plan_cs_aro_rv` vs `cs_aro`) | 66.37 | 59.95 | -0.20 / **+6.61** |
| **2022** (Y22ARO's model, descriptive) | -18.90 | -11.70 | **-7.20** |

- **15 folds:** freqtrade reproduces the screen: -0.20 / +6.61 against -0.18 / +6.62. The sandbox check passes the frozen tolerances (99.5% trade match on arm and control, wallets within 0.05 pp, gain errors 0.01 / 0.003). So the rule FAILS on the same early half.
- **Where the late gain comes from:** two folds carry it, f11 +5.53 and f13 +2.35. The other 13 folds sum to -1.27.
- **Forward:** the same 72 trades, +0.05 pp. It points the right way, but at the noise floor.
- **2022:** it loses 7.2 pp, nearly all in Q2 2022 (-17.74 vs -10.91; the Luna and 3AC collapse). More stake at high volatility is more stake in a crash. The 2022 control's agree threshold is 0.762, from `research/control_sizer/pick.py` on a pick-only copy of the plan (its leak guard refuses a training window after the test); its verify shows 0 tag mismatches over 2,736 entry bars. Width cut 0.0784 (f14's).

**Reading:** not bear-robust. The late gain rests on two folds, and in a crash the same rule costs more than the late gain. The rule stays as screened; nothing is adopted.

## Round 6: the rolling sizer with a crash guard

Registered before either screen (`nnnc_first_uses.json` round_6); not blind. Where the guard is on, the factor is capped at 1 (no up-weight), and the norm is the guarded factor's mean on tail entries.

| Guard | Seed 1 | Seed 2 | Screen label |
|---|---|---|---|
| none (round 5) | -0.18 / +6.62 | -0.48 / +6.01 | FAIL |
| `btc`: BTC below its 768-bar EMA (on 49% of bars) | +0.20 / +0.61 | -0.22 / +0.62 | INERT (judge INCONCLUSIVE) |
| `down`: the pair's own 96-bar return < 0 | +0.47 / +1.92 | -0.01 / +2.27 | INERT (judge INCONCLUSIVE) |

- **Neither passes on its gains:** seed 2's early half is <= 0 in both. Neither goes to freqtrade (pre-registered), so their 2022 cost is not measured.
- **The INERT label is an instrument blind spot, not a null.** The screen and the judge call a rule inert when no trade's identity changes. A sizer that only changes stakes changes no identity, so it gets that label even though profits move. Round 5's sizer escaped the label only because its larger stakes reshuffled some trades. The labels are recorded as the frozen rules give them; the gains above are the reading.
- **The BTC guard keeps 0.6 of the 6.6 pp late gain.** So the gainful up-weights were mostly made while BTC was below its EMA, the same condition as the 2022 crash. This guard cannot separate the good high-volatility entries from the crash.
- **The down-move guard keeps about a third of the late gain** and evens out the early half.
- `--rules-tried` = 30.

### Round 6 follow-up: the screen fix, and option 2 in 2022

- **Screen fix** (`screen_rule.json` amendments): a fold now counts as changed when its trades OR only its stakes differ. This uses `stakes_hash` on sandbox records; freqtrade records are judged as before. The `null` rule still reads INERT (screen 32).
  - Re-screened under the fix, both guards FAIL: seed 1 passes and seed 2's early half fails (screens 33 and 34; gains as above).
- **Option 2 in 2022** (`NNNC_CS_ARO_RVD_Y22`, descriptive; its freqtrade guard reads the sandbox's 96-bar return exactly):

| 2022 | Total | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|---|
| cs_aro control | -11.70 | +1.82 | -10.91 | -1.99 | -0.62 |
| rolling sizer, no guard | -18.90 | +1.36 | -17.74 | -1.75 | -0.77 |
| rolling sizer, down-move guard | -15.67 | +1.14 | -13.99 | -1.71 | -1.11 |

The guard halves the crash cost (-4.0 pp against -7.2) but does not remove it. Its 15-fold gain (about +2 pp in total, all late) is smaller than one bear year's cost. Not bear-robust; not adopted.

## Round 7: breadth guard, then a narrower clip

Registered before either screen (`nnnc_first_uses.json` round_7); not blind. Both screens PASS on both seeds (screens 35 and 36), so each ran in freqtrade on the 15 folds, the forward window and 2022 (pp, arm minus control):

| Variant | Screen, seed 1 / seed 2 | Freqtrade 15 folds | Forward | 2022 (Q2) |
|---|---|---|---|---|
| no guard (round 5) | -0.18 / +6.62, -0.48 / +6.01 | -0.20 / +6.61 | +0.05 | -7.20 (-6.83) |
| **breadth guard** | +1.03 / +1.07, +0.58 / +1.27 | **+1.05 / +1.39**, judge PASS | +0.08 | **-1.57** (-1.73) |
| down-move guard, clip 0.8-1.25 | +0.60 / +1.05, +0.14 / +1.36 | +0.59 / +1.05, judge PASS | -0.07 | -2.50 (-2.09) |

- **Breadth guard:** no up-weight when more than half of the pairs fell over their last 96 bars. It is on 50% of bars, and its freqtrade guard matches the sandbox at 200 of 200 sampled times.
- **Sandbox check:** passes for both (99.5% trade match). Breadth's late gain is +1.07 in the sandbox against +1.39 in freqtrade, inside the tolerance; its wallets are within 0.34 pp.
- **Freqtrade judge:** PASS for both, PROVISIONAL. Paired, Sharpe and maxDD are all UNCHANGED, so neither gain is distinguishable from zero.
- **What the guard buys:** it cuts the 2022 cost from -7.2 to -1.6 pp, and the late gain falls from +6.6 to +1.4 with it. Most of the unguarded gain came from up-weights made while the market was falling, which is the same exposure that lost in 2022.
- **Size:** the breadth sizer's total, +2.4 pp over 3.7 years, is about 0.7 %/yr, and 2022 alone costs 1.6. The forward window is flat for both. Adoption is the user's call; nothing is switched on.
- `--rules-tried` = 34 (corrected 2026-11-07 in round 8: this line said 32, but the count includes the re-screens 33 and 34).

## Round 8: breadth recovery guard

Registered before its screen (`nnnc_first_uses.json` round_8); not blind. The breadth guard from round 7 stays, but it is released while breadth recovers: fewer pairs are down now than 24 h (96 bars) earlier. That releases about a quarter of the breadth guard's bars (71 against 97 of 200 sampled times), and the freqtrade guard matches the sandbox at 200 of 200.

| Variant | Screen, seed 1 / seed 2 | Freqtrade 15 folds | Forward | 2022 (Q2) |
|---|---|---|---|---|
| breadth guard (round 7) | +1.03 / +1.07, +0.58 / +1.27 | +1.05 / +1.39, judge PASS | +0.08 | -1.57 (-1.73) |
| **breadth recovery guard** | +1.30 / +1.35, +0.63 / +1.57 | **+1.33 / +1.65**, judge PASS | +0.08 | **-5.30** (-5.58) |

- **Sandbox check:** passes (99.46% trade match, wallets within 0.33 pp; late gain +1.35 in the sandbox against +1.65 in freqtrade, inside the tolerance).
- **Freqtrade judge:** PASS, PROVISIONAL. Paired UNCHANGED (p 0.10), Sharpe and maxDD UNCHANGED. 62.93 pp against cs_aro's 59.95.
- **What the release buys:** +0.54 pp more over the 15 folds than the breadth guard (+2.98 against +2.44, about 0.8 %/yr in all), and it costs 3.7 pp more in 2022, nearly all in Q2 (Luna): -5.58 against -1.73. The release lets up-weights back in on the relief bounces inside a crash.
- Not bear-robust; nothing is switched on. Adoption is the user's call.
- `--rules-tried` = 35.

## Round 9: persistent and BTC-gated recovery, and the breadth guard on seed 2

Registered before any screen or run (`nnnc_first_uses.json` round_9); not blind. Both new guards are round 8's release with a stricter condition. Each freqtrade guard matches the sandbox at 200 of 200 sampled times. Of 97 breadth-guard times, round 8 releases 26, the 72 h version 6 and the BTC-gated version 5.

| Variant | Screen, seed 1 / seed 2 | Freqtrade 15 folds | Forward | 2022 (Q2) |
|---|---|---|---|---|
| breadth guard (round 7) | +1.03 / +1.07, +0.58 / +1.27 | +1.05 / +1.39 | +0.08 | -1.57 (-1.73) |
| recovery, 24 h (round 8) | +1.30 / +1.35, +0.63 / +1.57 | +1.33 / +1.65 | +0.08 | -5.30 (-5.58) |
| recovery, 24 h and 72 h | +0.97 / +1.03, +0.52 / +1.23 | +0.99 / +1.34 | +0.08 | -3.86 (-4.00) |
| recovery, 24 h and BTC >= EMA768 | +1.05 / +1.03, +0.57 / +1.23 | +1.07 / +1.34 | +0.08 | -1.57 (-1.72) |
| **breadth guard, seed 2** (freqtrade) | | **+0.61 / +1.58** vs cs_aro_s2 | | |

- **All freqtrade judges PASS, PROVISIONAL; paired, Sharpe and maxDD UNCHANGED** (p 0.18, 0.17 and seed 2's 0.21). Sandbox checks pass for all three arms (99.46% trade match, wallets within 0.34 pp). The match is the same figure on both seeds because the width book's entries do not depend on the model; only stakes change.
- **72 h persistence:** removes too little of round 8's crash exposure (2022 -3.86) and loses part of the 15-fold gain. Worse than the breadth guard on both counts.
- **BTC-gated release:** almost identical to the breadth guard (2022 -1.57, 15 folds +2.41 against +2.44). BTC is below its EMA in nearly every falling-breadth window, so the release almost never fires. It adds nothing.
- **Breadth guard on seed 2:** replicates in freqtrade, +0.61 / +1.58 (sandbox +0.58 / +1.27). Total +2.19 pp, about 0.6 %/yr; seed 1 was +2.44. It stays the most bear-robust variant, and still small.
- The seed 2 judge needs record tags `<tag>_<fold>_s2`, which `judge._recs` does not build from a judge plan; the check overrode `_recs` to read each fold's `arm_tag` from the plan (seed 1 reproduces round 7 exactly through it).
- Nothing is switched on. `--rules-tried` = 37.


## Round 10: stake less in broad sell-offs (breadth de-risk)

Registered before any code or screen (`nnnc_first_uses.json` round_10); not blind. Each variant is capital-neutral: the factor is divided by its mean on the book's validation-tail entries.
- `breadth_derisk`: ×0.5 where round 7's breadth guard is on.
- `rolling_sizer` with `derisk`: the breadth-guarded rolling stake, ×0.5 where the guard is on.

| Variant | Screen, seed 1 / seed 2 (early / late) | 2022, wallet % (vs control) | 2022 Q2 vs control |
|---|---|---|---|
| control (cs_aro) | | -11.70 | |
| breadth guard (round 7) | +1.03 / +1.07, +0.58 / +1.27 | -13.27 (-1.57) | -1.73 |
| **de-risk alone** (screen 40) | +2.27 / -1.28, +1.81 / -0.45 FAIL | -10.38 (**+1.32**) | **-1.86** |
| **breadth guard + de-risk** (screen 41) | +3.48 / -0.60, +2.57 / +0.06 FAIL | -10.84 (+0.87) | -3.21 |

- **Both screens FAIL on the late gain.** That repeats rounds 5–9: the late folds' good trades are in falling markets.
- **The guard is on at 72–92% of the book's entries** (norm_derisk0.5 is 0.54–0.64). The width book buys dips, so it mostly fires when most pairs are falling. A capital-neutral de-risk is therefore ×0.85 on most entries and ×1.7 on the few made while the market is not falling.
- **2022:** both variants beat the control over the year, but both lose more in Q2, the Luna crash. The gain is the up-weighted breadth-off entries in Q1 and Q4, not a smaller crash.
- **The fillable cap:** about half of the 2022 trades sit at it, which caps each order at 1/10 of the candle's quote volume. There a smaller factor leaves the stake unchanged, so stake scaling cannot reach much of the crash exposure.
- **Incident:** the combined variant first ran as `rvd`, which round 6's down guard already owns (`plan_y22cs_aro_rvd`, `NNNC_CS_ARO_RVD_Y22`). The sed copy overwrote those tracked files, and `run_folds` skipped the "evaluated" folds, so round 6's numbers came back: −15.67, flagged because the stakes did not match the class's own factor. The files were restored from git, the variant was renamed `bdk` and re-run, and its stakes now match the class factor (first trade 391.0 = 0.652 × 600).
- Nothing is switched on. `--rules-tried` = 39.

## Round 11: Holt trend and relative weakness as cs_aro sizers, both directions

Registered before any code or screen (`nnnc_first_uses.json` round_11). These are the open to-do from 038 and btc_corr.
- **The trend state:** the mean 48-bar forecast of 038 vote C's four damped-Holt members (32, 64, 128 and 256 closes), computed at the book's rows by `trend.py` into `trend_f48.parquet`.
- **The relative-weakness state:** `rel96`, the pair's ret96 minus the mean ret96 of the other pairs (`garch_pole.rel96`).
- **The weights:** 1.0 on the favoured side and 0.5 on the other, divided by the mean on the validation-tail entries (`trend_refs.json`).

| Rule (screen id) | Seed 1 early / late | Seed 2 early / late | Outcome |
|---|---|---|---|
| trend, with (42) | +1.40 / -0.81 | +0.59 / +0.15 | FAIL |
| trend, against (43) | -2.06 / +0.38 | -1.66 / -0.31 | FAIL |
| relative weakness, idiosyncratic dips (44) | +0.13 / +0.09 | +0.82 / -1.14 | FAIL |
| relative weakness, systematic dips (45) | -1.49 / -0.51 | -2.28 / +0.77 | FAIL |

- **No direction gains in both halves on both seeds,** and every paired verdict is UNCHANGED.
- **The trend reads "up" at only about 14% of the book's entries.** The book buys dips, so the forecast trend is nearly always down there, and the trend state carries little information inside the book.
- **Relative weakness splits about 55/45, and neither side earns more.** The width sort already holds what this state would add.
- Per the pre-registration, no freqtrade port. Nothing is switched on. `--rules-tried` = 43.
