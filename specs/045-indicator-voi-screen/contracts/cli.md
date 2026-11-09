# CLI contract — research/indicator_voi

All from `user_data/strategies` with `PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.indicator_voi.<step>`.

| step | reads | writes | exit codes |
|---|---|---|---|
| `extract` | 044 off trades, 037 cache | results/trades.feather, deltas.feather, columns.json | 0; 5 if any 044 window missing |
| `instrument` | deltas, 044 census sink, k.json, descriptive_split.json | instrument.json (a, b) | 0 ok; 1 check failed |
| `stage1` | trades, deltas, columns, instrument | stage1.json; instrument.json (c, d) | 0; 1 instrument failed; 2 not registered |
| `stage2 [--all-persistence] [--challengers]` | stage1, 037 cache | stage2.json, forecasts.feather | 0; 2 not registered |
| `stage3` | stage1, forecasts | stage3.json | 0 |
| `verdict` | instrument, stage1, stage3 | verdict.json | 0; 1 INSTRUMENT_FAILED |
| `report` | all | report.md | 0; 2 missing verdict |

Every step that reads P&L (`stage1`, `stage3`, `verdict`) calls `common.refuse_unless_registered()` first: the
pre-registration must be tracked, clean, and committed before the step's input files were written.
