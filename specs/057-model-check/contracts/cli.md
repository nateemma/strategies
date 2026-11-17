# Contract: command line

```
PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check <command> --adapter <name> --plan <plan> [opts]
```

| Command | Does | Heavy? | Refuses when |
|---|---|---|---|
| `predict` | the single inference pass: writes `predictions/fNN.parquet` for every fold | yes (MLX inference) | another heavy job runs; any fold's weights missing (strict mode, never trains); pre-registration not committed |
| `inputs` | writes the per-pair TrainingFrame (inputs, target, fwd_ret, states) | light (CPU) | predictions absent |
| `score` | fits baselines per fold, scores everything, runs instrument checks | light (CPU) | predictions or inputs stale |
| `card` | writes `report.json` + `card.md` with the verdict | light | scores absent |
| `all` | `predict` → `inputs` → `score` → `card` | as `predict` | as above |

Options: `--folds f02-f14` (default: every fold in the plan), `--extra-plan <plan>` (repeatable; e.g. tgt_raw16_f15),
`--cost-bp 10`, `--seed 1`, `--out research/model_check/runs`, `--replay-bars 200`. Eras for every fold come from the
pre-registration (`research/model_check/preregistration.json` → `eras.<model_id>`); a fold with no declared era refuses.

The wall time of `score` + `card` is written to `timing.json` beside the card (SC-001); it is kept out of
`report.json` / `card.md` so reruns stay byte-identical (SC-003).

Exit codes: `0` card written (any verdict), `2` refused (message names the reason), `1` error.
Output is deterministic: the same inputs give byte-identical `report.json` and `card.md`.
