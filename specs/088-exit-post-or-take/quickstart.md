# Quickstart: Kraken exit post-or-take screen

Prerequisites: the 086 MX runs and sidecar (`research/kraken_mx/`), the 087 amendment-1 rule, Kraken 1-minute feathers
(`kraken_priced`, `kraken_f15`), network access to Kraken's public API. CPU only; no bot is touched.

## 1. Unit test

```sh
cd user_data/strategies && PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m pytest -q research/exit_pot/test_pot.py
```
Expected: the boundary rule keeps a trade at `time + 59.999 s` and drops one at `time + 60 s`; truncating a synthetic
window leaves features unchanged.

## 2. Decisions and labels

`... -m research.exit_pot.pot decisions` → `out/decisions.csv`; prints counts per period and seed, which must equal the
custom exits with an order from `mx._mech` (walk-forward ≈ 1,050, 2022 ≈ 490, f15 ≈ 90).

## 3. Fetch, verify, features, check

`fetch` (≈ 1–2 h, resumable: re-running skips complete windows), then `verify`, `features`, `check`. Expected:
windows ≥ 98 % per period, ≥ 99 % of minutes agree, truncation 0 changes, reconciliation within 1 %, `instrument PASS`.

## 4. Screen (only after the pre-registration is committed)

`... -m research.exit_pot.pot screen` → `out/screen.json` with the verdict PASS or STOP. If `instrument.json` fails,
`screen` refuses and prints no savings.

## 5. End to end

`nohup zsh research/exit_pot/run_pot.sh >> research/exit_pot/out/run_pot.log 2>&1 &`
