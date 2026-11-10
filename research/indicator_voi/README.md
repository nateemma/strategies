# 045 Indicator value-of-information screen on the gbb width book

Which 037 indicator columns' FUTURE (24 bars ahead) would be worth knowing for the width book's trades, and can
any of those futures be forecast beyond persistence? Offline: the population is 044's off-arm trades (1583,
= `w_free` on 15 folds + the 2022 quarters); the indicator source is the 037 harvest cache. No backtest, no
training of NN models. Spec: `specs/045-indicator-voi-screen/`. Rule: `preregistration.json`. A SCREEN.

## Run

From `user_data/strategies` with `PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.indicator_voi.<step>`:

1. `extract` → results/trades.feather, deltas.feather, columns.json (seconds)
2. `instrument` → instrument.json checks (a) cache ≡ 044 census bit, (b) 044 split reproduced
3. `stage1` → stage1.json; controls first (c) forward return passes, (d) placebo fails (≈ 15 s)
4. `stage2` → stage2.json, forecasts.feather; checkpoints in results/stage2_parts/ (resume = re-run;
   delete the parts after any input change). Persistence for all columns ≈ 4 min; challengers I/N for the
   stage-1 selection take hours (HGB, one heavy job)
5. `stage3`, `verdict`, `report`

Every step that reads P&L refuses unless the pre-registration is committed, clean, and older than its inputs.

## Traps

- 13 E0 trades (LINK/NEAR/ZEC, 2022-01-20..27) fall on the cache's warm-up bars (`meta:data_ok = 0`): they are
  unmatched in every column.
- Stage 1 survivors are mostly the trade's own return in disguise (moving averages, band levels): read the
  `spearman_fwd` and stratified-gain columns before calling anything "valuable".
- Many 037 columns are byte-identical copies under other class prefixes; stage 2 computes each distinct one once.
