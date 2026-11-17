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

Options: `--folds f02-f14` (default: every fold in the plan; f00/f01 always `excluded`), `--cost-bp 10`,
`--seed 1`, `--out research/model_check/runs`, `--replay-bars 200`.

Exit codes: `0` card written (any verdict), `2` refused (message names the reason), `1` error.
Output is deterministic: the same inputs give byte-identical `report.json` and `card.md`.
