# CLI: research/burst_forward

Run from `user_data/strategies` (`zsh -ic` for `run`):
`PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.burst_forward.<module>`

| module | does | exit |
|---|---|---|
| build | writes the four forward plans, checks keys/weights | 0 / 2 refused |
| run | run_folds per arm (neutral, width, sizer, placebo) | 0 / rc of run_folds / 2 refused |
| instrument | checks i–v → instrument.json | 0 ok / 1 failed / 2 refused |
| analyze | the reading → reading.json (INSTRUMENT_FAILED if the instrument is not ok) | 0 / 2 |
| report | → report.md | 0 / 2 |

**Refusals:**
- run refuses if the pre-registration is not committed and clean, if FREQTRADE__API_SERVER__JWT_SECRET_KEY is
  unset, or if another freqtrade backtest is running;
- every module refuses if the pre-registration is missing or changed.
