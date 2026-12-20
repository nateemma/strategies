# CLI contract: `research.exit_pot.pot`

Run from `user_data/strategies` with `PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.exit_pot.pot <step>`.
Each step exits 0 on success, non-zero on a failed check; outputs go to `research/exit_pot/out/`.

| Step | Reads | Writes | Fails when |
|---|---|---|---|
| `decisions` | 086 MX trades + sidecar (seeds 1, 2; wf, y22, f15), 087 rule, tiers | `decisions.csv` | decision count ≠ custom exits with an order |
| `fetch [SYM ...]` | `decisions.csv`, Kraken public Trades | windows, `manifest.json` | never on network errors (retries); reports incomplete windows |
| `verify` | windows, 1-minute feathers | `verify.json` | < 99 % minutes agree |
| `features` | windows, decisions, 1-minute feathers | `features.csv` | a decision without features is not listed as missing |
| `check` | all of the above | `instrument.json` | any instrument condition fails |
| `screen` | features, decisions, instrument, `preregistration.json` | `screen.json` | instrument not PASS or no pre-registration (refuses; prints no savings) |

`run_pot.sh` runs `decisions fetch verify features check`, stops on failure, then `screen` only if
`preregistration.json` is committed (its commit is checked with `git log`), then commits outputs.
