# CLI contract: research.burst_sizer

From `user_data/strategies`: `PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.burst_sizer.<step>`.

| step | does | refuses when |
|---|---|---|
| `build` | writes shares.json, the NNNC_BS_* classes (+ .json), and plans `evaluation/folds/plan_<run id>.json`; asserts the model keys equal the base classes' and the WIDTH_CUTS equal w_free's | a key or cut differs; w_free's recorded trades are missing |
| `run [--arm A] [--user-approved]` | runs the plans' folds sequentially through `evaluation/run_folds.py` (one process at a time) | the pre-registration is not committed or clean; the 036 gate is closed and there is no `--user-approved`; another freqtrade backtest is running |
| `instrument` | checks i–v → instrument.json | the pre-registration is not committed |
| `judge` | verdict.json by the rule | the pre-registration is not committed, or a record is older than it |
| `report` | report.md | verdict.json is missing |

Exit codes: 0 ok, 1 INSTRUMENT_FAILED, 2 refused.
