# CLI contract: research/exit_dec/dec.py

`PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.exit_dec.dec <cmd>` from `user_data/strategies`.

| cmd | reads | writes | exit code |
|---|---|---|---|
| labels | 089 books (base + TPX/TMX/HAX, all periods, seeds), 089 bound.json | out/labels.csv, out/labels_info.json | 0 iff every point/period/seed reproduces 089 |
| features | labels.csv, 1-minute feathers, crash flags, BTC 15m | out/features.csv, out/features_info.json | 0 iff no truncation change |
| check | the above | out/instrument.json | 0 iff instrument PASS |
| screen | instrument.json (must pass), committed clean preregistration.json, labels, features | out/screen.json | 0 (verdict inside) ; 1 if refused |

`run_dec.sh`: refuses if another research job runs; runs labels → features → check → screen; commits
`research/exit_dec` path-limited.
