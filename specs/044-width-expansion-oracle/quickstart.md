# Quickstart: Width-Expansion Oracle

From `user_data/strategies`, with `PYTHONPATH=.:evaluation` and `../../.venv/bin/python`. Sweeps run from
the repo root after `source ~/.freqtrade_env`. One heavy job at a time; never touch pids 2661 / 41849.

1. **Tests**: `pytest -q utils/tests research/leak_oracle/tests research/width_oracle/tests` — all green,
   including 043's unmodified tests.
2. **Instrument** (US1): byte identity of `NNNC_W_FREE_WX` (off) vs `NNNC_W_FREE` on f00, refusal of a
   census/perfect class in dry-run, model-key equality → `research/width_oracle/instrument.json`.
3. **Commit `preregistration.json`**, then `generate --stage census` and `sweep --arms census`.
4. `census` → `results/k.json` (k, pass share per era) and the check census trades == off trades
   (after step 5).
5. `generate --stage gate` (now with k) and `sweep --arms off,perfect`.
6. `cells` then `gate` → `results/gate.json`. Expected: a pass/fail per era with off/perfect net5.
   On fail: `verdict` (DONT_BUILD_NO_CEILING) and `report`; stop.
7. On pass: `calibrate`, `generate --stage ladder`, `sweep --arms ladder` (~5 h), `predictors`,
   `sweep --arms replay`, `cells`, `verdict`, `report`.

Check after every sweep: `grep -c 'DONE \([0-9]*\)/\1'` equals the plan count, and no fold record's model
key differs from the reference (`gate` / `verdict` refuse otherwise).
