# Quickstart: 046 burst sizer

1. `build` → classes, plans and shares; the model-key assertion prints one key per base.
2. `pytest research/burst_sizer/tests` → stake algebra, tag composition, placebo determinism.
3. Commit `research/burst_sizer/preregistration.json` (+ code).
4. **Gate**: wait for `research/live_pnl/gate.json` to open or for the user's go-ahead.
5. `run --arm bs_neutral` then `instrument` (check i only is possible at this point). Expect neutral ≡
   w_free on f00 and f08.
6. `run` (the rest of the arms, sequentially; under 2 h) → `instrument` → `judge` → `report`.
7. Optional: `freqtrade lookahead-analysis` on NNNC_BS_FREE_f08.
8. Re-run `instrument`, `judge` and `report` and confirm they are byte-identical (FR-013).
