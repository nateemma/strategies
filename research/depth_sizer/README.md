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
