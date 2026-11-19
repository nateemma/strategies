# CLI contract: `python -m research.flh <command>`

Run from `user_data/strategies` with `PYTHONPATH=.:evaluation`. Heavy commands (marked H) refuse with exit 3 if
another heavy job (run_folds, freqtrade backtest/hyperopt, 057 `predict|all`, another flh heavy command) is running.

| Command | H | Arguments | Effect | Output |
|---|---|---|---|---|
| `build-cache` | | `--inputs NAME [NAME..]` `--labels NAME [..]` | builds per-pair full-history frames / labels once; runs each label's look-ahead self-test | `cache/…parquet`; self-test table; exit 4 if a self-test fails |
| `cell` | H | `--label L [--label-param k=v]` `--inputs I` `--window W` `--arch A` `--size S` `--recipe R` `--seed N` `--folds screen\|all\|f02,f04` `[--mode harness\|production]` | trains + predicts one cell, then runs the 057 card on it | `runs/<hash>/`, 057 card dir; one summary line |
| `repro` | H | `[--target cs_tba]` `[--folds …]` | reproduction gate (inference parity, retrain parity) | `repro.json` + PASS/FAIL; exit 5 on FAIL |
| `diagnose` | H | `--label L` `--inputs I` `--window W` `[--variants FILE]` | diagnostics, then declared variants one space at a time | `diagnosis/<label>.json` + md; adopted recipe or none |
| `matrix` | H | `--matrix FILE` `[--dry-run]` | expands, skips complete cells, runs the rest one at a time; refuses (exit 5) unless `repro.json` is PASS | per-cell runs + cards; progress log |
| `table` | | `--matrix FILE` `[--out PATH]` | comparison table + capacity / window readout from finished cells | markdown + json |
| `promote` | | `--matrix FILE` | applies the committed promotion rule | promotion list (exploratory if rule committed after first read) |

Exit codes: 0 ok · 2 bad arguments / unknown registry name · 3 busy · 4 label self-test failed · 5 gate missing or
failed · 6 memory pre-flight refused · 1 other error (traceback in the cell's log).
