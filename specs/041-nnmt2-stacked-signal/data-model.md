# Data Model: NNMT2

## Head declaration (`NNMT2Strategy.HEAD_SPECS`)

An ordered mapping from head name to its spec. The order is the model's output order and the training
dict's order.

| head | n_classes | label source | classes | metric target class | signal input |
|---|---|---|---|---|---|
| trading | 3 | NNMT `get_trading_classes` (gbb_path) | 0 sell, 1 hold, 2 buy | 2 | — |
| vx8 | 2 | `_vx_labels.vx_label(H=8, k=2.9697)` | 0 no move, 1 move | 1 | yes |
| vx16 | 2 | H=16, k=4.405 | same | 1 | yes |
| vx48 | 2 | H=48, k=8.096 | same | 1 | yes |
| vx96 | 2 | H=96, k=11.7736 | same | 1 | yes |
| vx192 | 2 | H=192, k=17.136 | same | 1 | yes |
| signal | 3 | triple barrier, horizon 48; buy +2%/−5% (min_gain 0.02), sell −2%/+5%; sell wins | 0 sell, 1 hold, 2 buy | 2 | reads the five p(move) |

**Fields per entry**: `classes`, `target` (the metric target class), `inputs` (signal only), and
`horizon` and `k` (vx heads only; `None` otherwise). Label sources follow from the name: `trading`,
`vx<H>` and `signal`. All values are JSON-serialisable, so the model key can include them.

**Validation rules**:
- Head names are unique.
- Every name in `signal.inputs` is a 2-class head declared before `signal`.
- The trading head is present, with 3 classes.
- The k values equal `research/vx_heads/stage0.json` (a unit test checks this).

**Merge rule**: a subclass extends or overrides by `{**Parent.HEAD_SPECS, name: spec}`. The ablation twin
sets `signal.inputs = ()`.

## Task weights (`_CLASSIFIER_TASK_WEIGHTS`)

`{trading: 1.0, signal: 1.0, vx8: 0.25, vx16: 0.25, vx48: 0.25, vx96: 0.25, vx192: 0.25}`, normalised by
the trainer. Every `HEAD_SPECS` name must have a weight; a missing one is an error, not a silent 0.

## Training labels (per pair, per training window)

A dict from head name to an int array of length n (the trading label's length). They are built on the
same rows before windowing and one-hot encoded with the head's `n_classes`. A row whose horizon runs past
the loaded frame gets class 0 (vx: no move) or 1 (signal: hold).

## Model (`_NNMTHeadsLSTMModel`)

- **Per head:** `encoder_h` (LSTM F→nf → last step → LayerNorm → Dropout 0.25), then `decode_h`
  (Linear in→nf, ELU, Dropout, Linear nf→n_classes, softmax). nf = max(32, 2^⌈log2(F−1)⌉).
- **Signal:** `in = nf + |signal.inputs|`, and its input is `concat(h_signal, stop_gradient(p_move))`.
- **Output:** a dict from head name to softmax (B, n_classes).

## Signal table (`research/nnnc_framework/signals/MT2_fNN.parquet`)

Per fold test window, pair and bar, the existing columns (`date, pair, p_buy, p_sell, p_hold, buy_argmax,
enter_long, enter_tag, volume, close, rvol, atr_pct_roll, guard_metric, close_norm, adx, bb_width`), plus:
- `p_vx{8,16,48,96,192}_{nomove,move}`;
- `p_signal_{sell,hold,buy}`.

`p_buy` / `p_sell` / `p_hold` are the trading head.

## Score table (`user_data/data/head_sizer_nnmt2/HGB_fNN.parquet`)

`date, pair, p_buy`, where `p_buy` is `p_signal_buy`. It runs from the training-window start (the tail
pass) to the test end (the test pass alone). Meta in `HGB_fNN.json` holds the max difference of the test
rows from `MT2_fNN` (must be 0) and the sha256.

## Arm `cs_nnmt2`

- **Plan:** `plan_cs_nnmt2.json` (cs_aro's windows, `NNNC_CS_NNMT2_fNN`), with per-fold thresholds (4 dp).
- **Records:** `regime/arms/cs_nnmt2_fNN_FNN.json`.
- **Outputs:** `research/head_sizer/nnmt2/{preregistration,instrument,verdicts}.json`.
- **State:** planned → thresholds picked and verified → backtested → instrument → verdict.

## Instrument report (`research/nnmt2/instrument_f00.json`)

Per check: pass/fail and values:
- trading-label equality (rows compared, mismatches);
- vx positive rates;
- signal-label equality against `label:tb_buy`;
- gradient norms per head group;
- model keys and their distinctness.
