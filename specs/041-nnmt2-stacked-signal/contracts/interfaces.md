# Interfaces: NNMT2

## Trainer (`Predictors/MLXClassifierMultiTask.MLXClassifierMultiTask`)

New instance attributes. Each default reproduces today's behaviour exactly:

| attribute | default | meaning |
|---|---|---|
| `task_names` | `TASK_NAMES` (6 NNMT tasks) | heads trained, evaluated and returned, in order |
| `task_classes` | `{}`, which means 3 for any task | class count per head (label width, alpha length, metrics) |
| `task_target_class` | `{}`, which means 2 for any task | class treated as positive by precision / F1 in the metrics |
| `monitor_key` | `None`, which means `"val_trading_mcc"` | already exists (040) |

The rest is unchanged:
- **`train(df_train, df_test, train_results, test_results, ...)`:** `train_results` must contain every
  name in `task_names`.
- **`predict(data)`:** returns a dict with one entry per name in `task_names`, each `(N, n_classes)`.
- **`_task_weights()`:** when `task_weights_override` is set, it must cover every `task_names` entry, or
  the call raises. Weights are normalised over `task_names` only; keys outside it are ignored.

## Classifier type (`NNMT/NNMTClassifierMLX.py`)

- **`ClassifierTypeMLX.LSTM_HEADS = NNMTClassifierMLX_LSTM_Heads`.**
- **`NNMTClassifierMLX_LSTM_Heads.head_specs`:** the strategy's `HEAD_SPECS`, set before `create_model`.
  The model reads only `classes` and `inputs`.
- **`create_model(seq_len, num_features)`** returns a `_NNMTHeadsLSTMModel` whose call
  `(B, S, F) -> {name: (B, classes)}` follows `head_specs`.
- **`create_classifier_mlx(LSTM_HEADS, pair, nfeatures, seq_len)`:** unchanged signature.

## Strategy (`NNMT/NNMT2Strategy.NNMT2Strategy`, subclass of `NNMTStrategy`)

| name | kind | keyed | contract |
|---|---|---|---|
| `HEAD_SPECS` | class attr (ordered dict) | yes | `{name: {"classes": int, "target": int, "inputs": tuple, "horizon": int or None, "k": float or None}}`; see data-model.md; merged from the parent |
| `_CLASSIFIER_TASK_WEIGHTS` | class attr | yes (existing) | covers every head |
| `classifier_type` | class attr | yes | `ClassifierTypeMLX.LSTM_HEADS` |
| `get_training_labels(df)` | method | yes | `{head: int array}`; trading identical to NNMT |
| `get_class_weights(arr, n_classes=3)` | method | yes | balanced over present classes, indexed over `n_classes` |
| `get_training_class_weights(train_labels, validation_labels)` | method | yes | per head, `get_class_weights(argmax(one_hot), _task_num_classes(task))` |
| `process_predictions(df, preds)` | method | no (inference) | trading entries; legacy `%regime/%risk/%momentum/%flow/%profit` written NEUTRAL (bailout inert); task filters off |
| `_task_num_classes(task)` | method | yes | `HEAD_SPECS[task]["classes"]` |
| `get_predictions(df, clf)` | method | no (inference) | trading → `argmax_with_threshold`, all heads → `_head_probs` |
| `HEAD_CLASSES` | class attr | no (existing ignored) | `vxH → (nomove, move)`, `signal → (sell, hold, buy)` |

`NNMTStrategy._task_num_classes(task)` is a new hook that returns 3. It is used in the one-hot step and
changes nothing for NNMT.

## Dataframe columns written at inference

- `%predict_prob_sell/hold/buy` (trading);
- `%p_vx{H}_nomove`, `%p_vx{H}_move`;
- `%p_signal_sell/hold/buy`.

Values are NaN outside predicted rows.

## Research CLI

```text
PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.instrument --fold f00
PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.diagnostics
PYTHONPATH=. ../../.venv/bin/python -m research.nnnc_framework.signals --models MT2
PYTHONPATH=user_data/strategies:user_data/strategies/evaluation .venv/bin/python -m research.head_sizer.signals --arm nnmt2 --fold fNN
...                                                              -m research.head_sizer.pick --arm nnmt2 --fold fNN [--verify]
...                                                              -m research.head_sizer.instrument --arm nnmt2
...                                                              -m research.head_sizer.judge --arm nnmt2
.venv/bin/python user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_mt2.json
.venv/bin/python user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_cs_nnmt2.json
```
