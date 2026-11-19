# Forward-label feasibility harness (058)

**Question it answers:** can architecture *A* learn forward-looking label *L* from inputs *I* (window *W*)? And does
that skill reach the realised forward return, beyond a linear model and a small tree given the same window? No entry
gates, exits, stake sizing or backtest P&L are involved. The answer is a 057 model card per cell.

**What it does not answer:** whether a strategy makes money. A cell that passes the promotion rule earns a backtested
arm. Acceptance is still decided by cost- and stop-aware P&L (Constitution III).

Spec / plan: `specs/058-forward-label-harness/`. Code: `research/flh/`. Scoring: `research/model_check`, through the
`flh` adapter.

## Commands

Run from `user_data/strategies` with `. ~/.freqtrade_env; export PYTHONPATH=.:evaluation; PY=../../.venv/bin/python`.

| Command | Heavy | What it does |
|---|---|---|
| `$PY -m research.flh build-cache --inputs aro24 raw8 --labels multi_horizon_vote` | | Builds per-pair full-history frames and labels once. Runs each label's look-ahead self-test and each input set's causality check. |
| `$PY -m research.flh repro` | yes | Reproduction gate against the 057 cs_tba card. Matrices and diagnosis refuse until it passes. |
| `$PY -m research.flh diagnose` | yes | Recipe diagnosis on the pre-registered label. Writes diagnostics first, then tries the declared variants one parameter space at a time. Adopts `harness-v1` or records why none passed. |
| `$PY -m research.flh cell --label L --inputs I --window W --arch A [--size m] [--recipe R] [--folds screen]` | yes | Trains, predicts and cards one cell. |
| `$PY -m research.flh matrix --matrix research/flh/matrices/m1.json [--dry-run]` | yes | Runs every incomplete cell, one at a time. Resumable. |
| `$PY -m research.flh table --matrix …` | | Comparison table plus a readout of how skill scales with model size and with window length. |
| `$PY -m research.flh promote --matrix …` | | Applies the pre-registered promotion rule. |

Heavy commands refuse while another heavy job runs: run_folds, a freqtrade backtest or hyperopt, a 057 `predict|all`,
or another harness heavy command.

## How a cell is built

- **Frames:** each input set's provider strategy builds the frames with its own steps (MINIMAL indicators and
  `add_additional_indicators`). They are cached unscaled and never rebuilt per cell.
- **Labels:** the provider strategy's own `get_training_labels`, or a function label (`ret_sign_h48`). Classes are
  SELL 0, HOLD 1, BUY 2; -1 is unknown (neither trained on nor scored).
- **Scaling:** a RobustScaler fitted on the fold's training rows only (Constitution XI), then clipped to ±10.
- **Splits:** validation is the last 20% of the training span. A training row needs `t + H` before the validation
  start, and a validation row needs `t + H` before the test start (purge). Windows use real preceding bars, never
  zero padding.
- **Training:** the architecture's own `create_model` module, trained by the harness loop. The default recipe is
  production's: focal loss with balanced alpha, Adam 1e-4, clip 1.0, batch 2048, plateau 8, and early stopping on
  validation MCC with patience 20.
- **Card:** the 057 pipeline. Head `buy` = p_buy against the label being BUY, plus AUC against the realised forward
  return. For fairness, the baselines see the same window: lags 0, 1, 2, 4, …, W/2 plus the rolling mean and standard
  deviation over W of every input.

## Plug in your own

```python
from Predictors.MLXClassifierNary import MLXClassifierNary
from research.flh.registry import register_arch, register_label, register_inputs

class MyNet(MLXClassifierNary):
    def create_model(self, seq_len, num_features):    # (B, seq_len, F) -> (B, 3) softmax
        ...

register_arch("MYNET", MyNet, sizes={"m": {}, "l": {"hidden": 128}})
register_label("my_label", horizon=24, fn=my_fn)      # my_fn(df, **params) -> int array (0/1/2, -1 unknown)
register_inputs("my_set", "SomeProviderStrategy")     # provider's own frame steps and model input columns
```

Worked example: `research/flh/examples/tiny_gru.py`. A label must pass the look-ahead self-test: perturbing bar k may
change labels only at bars ≥ k − H.

## Reading the results

- `table` groups cells by (label, inputs). For each cell it shows own-label AUC (with the tree's), return AUC, and
  model minus linear / tree (`+` / `-` = the 95% CI excludes 0), plus top-decile net bp per era.
- The readout answers: is the label learnable on these inputs? Does any architecture beat the tree in both eras (by
  point estimate, and by CI)? Does skill rise with size or with window length? How large is the seed spread?
- If every architecture is flat at the tree's level, the ceiling is the inputs, not the model. The next step is then
  new information (order flow, funding, depth).
