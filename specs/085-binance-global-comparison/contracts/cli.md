# Contract: command line (085)

Run from `user_data/strategies` with `PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.venue_global.<module> <cmd>`.

| Module / command | Does | Exit code |
|---|---|---|
| `data fetch [--until YYYY-MM-DD]` | Downloads missing monthly files (and daily files for the current month) for 12 symbols × {15m, 1m}, verifies each against its `.CHECKSUM`, and updates `manifest.json`. Never re-downloads a file that is already verified. | 0 ok; 1 any mismatch (file kept aside, not used) |
| `data convert` | Builds the 15m and 1m feathers, fills gaps, runs the acceptance checks, and writes `out/data.json` | 0 accepted; 1 refused (names the pair and check) |
| `data flags` | Builds 079 A1 crash flags and 200-day BEAR days on Binance prices (`out/flags_A1_global.json`, BTC 15m feather path) | 0 |
| `books build` | Writes the configs, classes and plans for the 4 books × 3 periods × 2 seeds | 0 |
| `books keys` | Checks every plan resolves to its source plan's model key | 0 none differ; 1 otherwise |
| `readout check` | Instrument: data accepted, logs (config, datadir, model key), crash holds exact, BEAR stakes exact, maker-fill share 0.5–1.5 × E2's, no zero-trade book. Writes `out/instrument.json` | 0 PASS; 1 FAIL (no P&L read) |
| `readout results` | Refuses unless the instrument passed. Writes `out/results.json` (net, sensitivity, cost swap, cash floor) | 0 / 1 |
| `report` | Writes `docs/BINANCE_GLOBAL.md` from `out/results.json` and the recorded venue results; adds the README link line if missing | 0 |

**Runner**: `zsh research/venue_global/run_global.sh` (log `research/venue_global/out/run_global.log`).
- **Steps**: fetch, convert, flags, build, keys, the 24 runs on CPU (`FT_MLX_DEVICE=cpu`, `FT_MODEL_EVAL_STRICT=1`, `FT_CRASH_FLAGS` and `FT_BEAR_BTC` set to the global files), check, results, report.
- **Commit**: path-limited, explicit files, attribution line.
- **Refusals**: refuses to start if another research job is running. Stops at the first failing step, and never reads P&L after a failed check.
