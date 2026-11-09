# 044 Width-expansion oracle on the gbb width book

Would knowing that Bollinger band width will expand over the next 24 bars
(`bb_width[t+24] / bb_width[t] > k`) make the width book (`NNNC_W_FREE`) better after costs, in every era?
Only if it would: how much forecast skill does that take, and does any causal predictor have it beyond
persistence? Spec: `specs/044-width-expansion-oracle/`. Rule: `preregistration.json`. A SCREEN (NNNC is
suspended until the 036 cost gate opens).

The instrument is 043's `utils/LeakOracle.py` (census mode, `sigma_fn`) with
`NNNC/NNNC_W_FREE_WX.py` registering the signal. E0 (2022) runs on the Y22 ARO weights
(`NNNC/NNNC_W_FREE_Y22.py`, f14's cut) and is DESCRIPTIVE.

## Run

From `user_data/strategies` with `PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.width_oracle.<step>`;
sweeps from the repo root after `source ~/.freqtrade_env` with
`PYTHONPATH=user_data/strategies:user_data/strategies/evaluation .venv/bin/python -m research.width_oracle.sweep`.

1. `generate --stage census`, `sweep --arms census`, `census` → `results/census.json`, `results/k.json`
2. `generate --stage gate`, `sweep --arms off,perfect`, `census --check` → `instrument.json`
3. `cells`, `gate` → `results/gate.json`. A failed gate ends the study (DONT_BUILD_NO_CEILING).
4. Gate passed only: `calibrate`, `generate --stage ladder`, `sweep --arms ladder` (≈ 5 h), `predictors`,
   `generate --stage replay`, `sweep --arms replay`, `cells`, `verdict`, `report`.

## Traps (from 043)

- `run_folds` skips a fold with a successful record `regime/arms/{arm_tag}_{FOLD}.json`: move records aside
  before a re-run after any data or code fix.
- An exchange outage makes every backtest exit rc 2 while `run_folds` exits 0 ("DONE 0/15"): `sweep` marks a
  plan failed unless `DONE n/n`, and cells/gate/verdict refuse missing windows.
- Any NNNC strategy started directly needs `PYTHONPATH=user_data/strategies` (it imports `utils.*`).
- A mixin must not override a `MODEL_KEY_METHODS` method (BaseStrategy lists `bot_start`): it re-keys the
  model and the arm would look for weights that do not exist.
