# 046 dymi_period burst sizer on the w_free width book

045 found that a width-book entry whose signal bar is in a DYMI volatility burst (`dymi_period < 14`) earns
more per trade in every era. This study stakes those entries 2× the calm ones, capital-neutral at the burst
share, on the model-free w_free book. It is judged against the recorded w_free run with the harness's sizer
rule plus paired IMPROVED, a placebo and E0. Spec: `specs/046-dymi-burst-sizer/`. Rule:
`preregistration.json`. Mixin: `NNNC/_burst_sizer.py`.

## Run

From `user_data/strategies`: `PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.burst_sizer.<step>`.

1. `shares` → shares.json (expanding burst share per fold from the 037 cache; no P&L)
2. `build` → NNNC_BS_* classes and plans; model keys asserted equal to the bases'
3. `run [--arm A] [--user-approved]` → fold backtests, sequential. **Refuses while the 036 cost gate is
   closed** unless the user lifts the NNNC suspension.
4. `instrument` → checks i–v (neutral ≡ w_free, liveness, flag = cache, entries, capital)
5. `judge` → verdict.json, then `report` → report.md

## Traps

- On w_free the liquidity cap already gives burst trades ~1.2–1.3× the stake of calm ones (more volume in a
  burst), so a per-trade USDT split overstates the burst effect. Read the per-stake (`*_ret_bp`) columns.
- Per-fold shares from the previous fold alone swing (f02 has 17 trades → s = 0.51); the expanding share is
  stable at 0.24–0.28.
- Tags gain a `:burst` / `:calm` suffix after any `:agree` / `:disagree`; WidthSizerMixin's `stake_weight`
  sees the stripped tag.
