# Cell and matrix contract

## Cell definition (canonical JSON; hashed)

```json
{"label": {"name": "multi_horizon_vote", "params": {}},
 "inputs": "raw8", "window": 64,
 "arch": "LSTM_RAW", "size": "m",
 "recipe": "harness-v1", "seed": 1,
 "folds": "screen", "mode": "harness"}
```

`cell_hash` = first 12 hex of sha256(canonical JSON + label code hash + input-set code hash + harness version).
Canonical JSON: sorted keys, no whitespace, params with explicit defaults filled in.

## Run directory `research/flh/runs/<cell_hash>/`
- `cell.json` (definition + hash + versions) — committed
- `summary.json` (per fold rows / class shares / epochs / timing / memory; per era headline numbers) — committed
- `folds/<fold_id>/weights.safetensors`, `pred.parquet` (`date, pair, pred__buy`), `curves.json` — git-ignored
- `card` → the 057 run dir `research/model_check/runs/flh__<cell_hash>__<matrix>/` (card.md + report.json committed)

A cell is **complete** iff `summary.json` exists with the same hash and the 057 `report.json` exists for it.

## Matrix file `research/flh/matrices/<name>.json`

```json
{"name": "m1", "recipe": "harness-v1", "seeds": [1], "folds": "screen",
 "labels": [{"name": "multi_horizon_vote"}, {"name": "ret_sign", "params": {"h": 48}}],
 "inputs": [{"name": "aro24", "windows": [16]}, {"name": "raw8", "windows": [16, 64, 256]}],
 "archs": [{"name": "LSTM_RAW", "sizes": ["s", "m", "l"]}, {"name": "Transformer", "sizes": ["m"]}],
 "exclude": [{"inputs": "aro24", "window": 256}]}
```

Expansion order = labels × inputs × windows × archs × sizes × seeds (deterministic). The runner processes cells in
that order, skipping complete ones, one at a time.

## Pre-registration `research/flh/preregistration.json` (committed before reads)
- `default_eras` by fold id (applies to every `flh__*` model id via the 057 lookup fallback; analyze G1), `screen_folds`, `gate` tolerance (AUC ±0.01, inference
  parity 1e-5), `recipe_bar` (own-AUC within 0.01 of tree, both eras), `promotion` rule (FR-020), `pass_bar`
  (057-v1 for the card's own verdict), `cost_bp`.
