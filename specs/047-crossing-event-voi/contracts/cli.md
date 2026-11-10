# CLI contract: research/crossing_voi

All commands run from `user_data/strategies`:

```
PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.crossing_voi.<module>
```

| module | reads | writes | exit codes |
|---|---|---|---|
| `events` | 045 trades.feather, 037 cache | results/events.feather, events.json | 0 ok, 2 refused |
| `instrument` | events.*, cache | results/instrument.json (checks a, b, e) | 0 ok, 1 failed, 2 refused |
| `stage1` | events.*, instrument.json | results/stage1.json (+ checks c, d into it) | 0 ok, 1 instrument failed, 2 refused |
| `stage0` | events.*, cache | results/stage0.json, mech_forecasts.feather | 0, 2 |
| `stage2` | stage1.json, mech_forecasts, cache | results/stage2.json, stage2_forecasts.feather | 0, 2 |
| `verdict` | instrument, stage1, stage2 | results/verdict.json | 0, 2 |
| `report` | all results | report.md | 0, 2 |

## Common rules

**Refusals.** Every module refuses (exit 2, `REFUSED:` lines on stdout) in these cases:
- preregistration.json is missing, not committed, or modified in the working tree;
- a freqtrade backtesting, lookahead-analysis or hyperopt process is running;
- a required input is missing.

**INSTRUMENT_FAILED.** `stage1` reads no P&L statistic beyond the controls when checks (a), (b) or (e) failed. If (c) or (d) fail, stage1.json records only the control rows, and verdict = INSTRUMENT_FAILED.

**Options.**
- `stage0 --events <id,...>` (testing) restricts the scope; it never runs during a registered run.
- `stage2 --phase {forecast,score}` lets the long HGB phase resume per (event, forecaster, window) from `results/stage2_parts/` (gitignored), as in 045.
