# 054 depth sizer backtest (w_free, b150w)

- **Pre-registration:** 890cf939 (`preregistration.json`).
- **Code:** mixin `NNNC/_depth_sizer.py`; package `shares.py`, `build.py`, `run.py`, `instrument.py`, `judge.py`.
- **Runs:** 6 arms, all finished 2026-11-11 (`run.log`).

## Result: INSTRUMENT_FAILED at check v (capital); no P&L read

- **Checks i-iv and vi pass:**
  - the neutral arm's trades are identical to the control's (hash equal);
  - stake dose 1.80, thin stake higher on 12 of 12 folds;
  - tag vs offline flag agreement 1.000;
  - entries match 99.8-99.9%;
  - the 3500 wallet leaves the control unchanged.
- **Check v fails in the late half.** Mean stake vs control is 0.886 (d3_free) and 0.814 (d3bs_free), where the
  bound is ±10%. The placebo arm passes (0.958).
- **Cause:** the expanding thin share lags a falling thin share. Early folds ran 30-65% thin, so the share used for
  late folds was 0.23-0.33, while the actual late shares were mostly 5-26% (f11: 7.6% of 263 trades vs 0.30 used).
  The normaliser 1/(1+s) therefore under-deploys capital when the actual share is below s.

## Amendment 1 (eb1e255b, user's choice): one-sided capital check → instrument OK → **VERDICT: PASS** (joint: NO_ADD)

- **Check v amended:** fails only on capital above 1.10× per half. Under-deployment can only bias the comparison
  against the arm. All six checks then pass.
- Detail: `verdict.json`; net-of-cost and capital figures: `net_and_capital.json`.

| comparison | Δpp early / late | paired Δ (CI pp/yr, p) | net of flat cost early / late | capital early / late | capital-normalised early / late |
|---|---|---|---|---|---|
| **d3_free vs w_free** (2500) | +1.56 / +7.39 | **+8.94** IMPROVED (0.91..4.02, p 0.001) | +1.57 / +7.65 | 0.97 / 0.89 | +2.8 / +9.1 |
| d3_placebo vs w_free | +3.26 / −3.28 | −0.02 UNCHANGED (p 0.99) | +3.33 / −3.17 | 0.99 / 0.96 | +3.8 / −3.2 |
| d3bs_free vs bs_free (3500) | −0.28 / +3.84 | +3.55 UNCHANGED (−0.21..2.20, p 0.11) | −0.08 / +4.14 | 0.91 / 0.83 | +2.9 / +6.4 |
| bs_free vs w_free (3500) | +3.96 / +4.61 | +8.57 IMPROVED (p 0.0001) | +3.80 / +4.64 | 1.04 / 0.98 | |

- **Risk is unchanged** for d3_free: Sharpe +0.35 (UNCHANGED), maxDD 5.80 vs 5.80.
- **The gain is concentrated in 2025-26.**
  - Early clears the 1 pp bar only narrowly (+1.56), and there the placebo did better (+3.26), so 2023-24 is not
    distinguishable from chance.
  - Late is +7.39 against the placebo's −3.28, which more than doubles the control's late half (6.08 → 13.47 pp).
- **Joint depth + burst is NO_ADD:** depth adds +3.8 late on top of burst but −0.3 early, consistent with the offline
  overlap (phi 0.51 in 2023-24).
- **Caveats:** both halves are non-blind (the sign was picked on 2023-26), and there is no live depth source yet.
  The blind test is the 053 forward reading.
- **Lookahead-analysis** (`lookahead_f08.log`, NNNC_D3_FREE_f08, 20 signals): 0 biased entry and 0 biased exit
  signals.
  - The "has_bias Yes" indicator list (regime, risk, %train_*, flow, momentum) is identical to 046's NNNC_BS_FREE_f08
    and is the known label / training-column artefact (see the lookahead model-key memory).
  - The depth file lookup can't be exercised by this tool, since the file doesn't truncate. Its causality comes from
    053's `test_truncation` and the bar-close (T = t + 15 min) lookup test in `tests/test_mixin.py`.

## Amendment 2 (39b05959, t90): trailing 90-day share, two-sided capital check restored → **PASS; joint ADDS**

- **Fix during the run:** the placebo's warm-up candles predated the share series. The series now starts
  2021-01-01 (95ef6717; the declared fallback rule; values from 2023 identical), and only the placebo was re-run.
- **Instrument:** all checks pass, including the original ±10% capital check: 1.02 / 0.99 (d3_free), 1.02 / 0.97
  (joint), 0.98 / 0.96 (placebo). Dose 1.73; thin stake higher on 12 of 12 folds.
- Detail: `verdict_t90.json`; net of the flat per-pair cost: `net_t90.json`.

| comparison | Δpp early / late | paired Δ (CI pp/yr, p) | net of flat cost early / late | risk |
|---|---|---|---|---|
| **d3_free_t90 vs w_free** | +4.15 / +8.01 | **+12.15** IMPROVED (1.72..5.02, p < 0.0001) | +3.94 / +7.91 | Sharpe +0.26 UNCHANGED; maxDD 6.18 vs 5.80 UNCHANGED |
| d3_placebo_t90 vs w_free | +2.94 / −0.07 | +2.87 UNCHANGED (p 0.15) | +3.06 / +0.09 | |
| **d3bs_free_t90 vs bs_free** (3500) | +2.33 / +5.75 | **+8.08** IMPROVED (0.89..3.66, p 0.0004) | +2.32 / +5.69 | UNCHANGED |

- **At equal capital the effect is larger and appears in both halves.** Amendment 1's under-deployment had
  understated it (+8.94).
- **2023-24 is still weak against the placebo:** +4.15 vs +2.94. The clear separation is 2025-26 (+8.01 vs −0.07).
- **Joint depth × burst now ADDS** (it was NO_ADD under the lagging share).
- **Not blind:** this re-run was chosen after amendment 1's P&L had been read, on the same 2023-26 data. Both 054
  verdicts are confirmations on the data that suggested the sign. The blind test is 053's forward reading.

## Step 2: the t90 depth sizer on cs_aro (464e06e3 `preregistration_cs_aro.json`, `ref_book.py`): PASS
- **Setup:** control cs_aro_b150w35 (base 150, wallet 3500); the thin share is trailing 90 days from cs_aro's own
  entries. Models are reused (key ec1ada7bc813568f).
- **Instrument (all pass):** neutral identical on f00 and f08; dose 1.73; flag agreement 100%; entries 100%;
  capital 1.06 / 1.00 (placebo 1.01 / 0.96).

| arm vs cs_aro | early | late | paired | risk |
|---|---|---|---|---|
| **depth sizer** | +3.84 | +4.07 | **+7.90 pp, IMPROVED, p 0.0008** (CI 0.84-3.63 pp/yr) | Sharpe and maxDD UNCHANGED |
| placebo | +2.47 | −1.65 | +0.82, UNCHANGED, p 0.56 | UNCHANGED |

- **Carries over and composes with cs_aro's agree sizer,** but it is smaller than on w_free (+7.90 vs +12.15 pp,
  about 2.1 vs 3.3 %/yr). Part of the depth gain overlaps what the control model already stakes up.
- **Same caveat as 054:** early is close to the placebo (+3.84 vs +2.47), so the clear separation is late.
- **Not blind:** same data and feature. This feeds G2 of research/sizer_adoption/preregistration.json: PASS, so
  DEPTH is not limited to w_free.
