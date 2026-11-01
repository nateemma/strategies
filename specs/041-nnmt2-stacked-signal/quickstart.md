# Quickstart: validating NNMT2

All commands run from `user_data/strategies` unless prefixed with the repo root. Source `~/.freqtrade_env`
first.

## 1. Trainer identity (before and after the R1 change)

```text
PYTHONPATH=.:NNMT ../../.venv/bin/python -m pytest NNMT/tests/test_multitask_identity.py -q
cd NNMT && ../../../.venv/bin/python -m pytest tests -q        # the NNMT suite, unchanged
```

Expected:
- the LSTM_RAW 2-epoch weight hash equals the golden hash recorded before the edit;
- every NNMT test passes.

## 2. NNMT2 unit tests

```text
cd NNMT && ../../../.venv/bin/python -m pytest tests/test_nnmt2.py -q
```

Expected:
- the signal loss gives exactly 0 gradient on the binary heads and non-zero on the signal head;
- each binary head's loss gives 0 gradient on other heads;
- output shapes match `HEAD_SPECS`;
- class weights equal the parent's on 3-class labels;
- the k values equal `stage0.json`;
- model keys are distinct from NNMT's, shared across post-model changes, and mainline for an unpinned
  base.

## 3. f00 instrument (cached data; no training)

```text
PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.instrument --fold f00
```

Expected in `research/nnmt2/instrument_f00.json`:
- trading label mismatches 0;
- vx positive rates within 0.35–0.45;
- signal buy label equal to `label:tb_buy`;
- `pass: true`.

## 4. Training (only after the vx chain has finished: one trainer)

```text
cd /Users/philprice95/projects/freqtrade
PYTHONPATH=user_data/strategies:user_data/strategies/evaluation .venv/bin/python user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_mt2.json --folds f00
```

Check the f00 training log (`/tmp/wf_train_MT2_f00.log`): seven task distributions; binary heads with 2
classes; monitor `val_signal_mcc`. Then run the remaining folds and build the tables (`signals --models
MT2`).

## 5. Sizer arm

For each fold: `head_sizer.signals --arm nnmt2`, then `pick`, then `pick --verify`. After all folds:
`run_folds plan_cs_nnmt2`, then `head_sizer.instrument --arm nnmt2`, then `head_sizer.judge --arm nnmt2`.

Expected:
- test score rows equal `MT2_fNN` exactly;
- 0 unscored tail run starts;
- 0 tag mismatches;
- the instrument passes in both halves;
- one verdict in `research/head_sizer/nnmt2/verdicts.json`.

## 6. Diagnostics

```text
PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.diagnostics
```

Output: `research/nnmt2/diagnostics.json`, labelled descriptive.
