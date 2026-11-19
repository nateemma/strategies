# Model check (057): is the model itself learning anything?

A backtest answers "does this book make money?". It cannot tell a model that learns nothing from a model whose skill
the trading rules waste. The model check answers the first question **without any trading framework**: it scores
every out-of-sample prediction a walk-forward model made against what it was trained to predict and against what a
trade would have earned, next to simple baselines on the same bars and inputs, and gives one pre-registered verdict.

- **What a pass means:** `MODEL_PASS` makes a model *eligible* for backtested arms. It is not evidence of a tradeable
  edge — adoption is still decided by cost- and stop-aware backtest P&L (Constitution III).
- **What a fail means:** `MODEL_FAIL` is grounds to diagnose the model (inputs, target, architecture) before running
  arms, not to abandon it.
- **`REFUSED_INSTRUMENT`:** the check could not trust itself on this model (see "Instrument checks"); no verdict.
- **`INCOMPLETE`:** a judged era was not scored (e.g. a one-fold dry run).

Spec, plan and design records: `specs/057-model-check/`. Code: `research/model_check/`.

## Run it

```
cd user_data/strategies
PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check all \
    --adapter nnpredict --plan tgt_raw16 --extra-plan tgt_raw16_f15
```

| Step | What it does | Cost |
|---|---|---|
| `predict` | one strict inference pass per fold through the fold's trained weights (never trains); a live replay of each fold's first days | the only heavy step; refuses if another heavy job runs or the pre-registration is not committed |
| `replay` | re-runs only the replay check against stored predictions | light |
| `inputs` | full-history frames per pair: the model's inputs, its own target, the realised forward return, market states | light |
| `score` | fits the baselines per fold and scores everything (writes `report.json`) | ~1 min for 15 folds x 10 pairs |
| `card` | renders `card.md` | seconds |
| `all` | the four in order | |

Output: `research/model_check/runs/<family>__<class>__<plan>/` — `report.json`, `card.md`, `timing.json`, and the
stored tables (`predictions/`, `table.parquet`, `train.parquet`). Re-scoring never re-runs inference; tables go stale
(and refuse) only if a fold's model key, the adapter version or the plan changes.

Before the first card of a model, its **eras and the pass bar are pre-registered** in
`research/model_check/preregistration.json` (`eras.<model id>`: `early` / `late` are judged, `already_read` and
`blind` are reported apart, `excluded` is skipped). A fold with no declared era refuses. Changing that file after
reading a card needs a committed amendment that says what was seen.

## Read a card

1. **Verdict** and its conditions: in BOTH judged eras, against the realised forward return,
   (a) the model's rank IC (regressors) / AUC (classifiers) 95% CI lower bound is above chance, and
   (b) the model beats persistence and a linear model on its own inputs (point estimates).
2. **Instrument checks** — any failure refuses the verdict:
   - *null at chance*: the model's own predictions with whole calendar days shuffled within each fold must score at
     chance (two-sided 0.001). A large null means the scoring pipeline leaks.
   - *positive control above chance*: the model's own target plus heavy noise must score above chance. A failure
     means the target or the forward return is misaligned.
   - *replay agreement*: the first days of each fold are re-predicted live (same load start); every bar must match.
   - *label agreement*: the target the check computes must match the one training used (≥ 99.5%).
   - *fitted artefacts* (Constitution XI 1.2.0): a shared fixed input scaler is allowed, its per-fold shift is shown,
     and folds where it moves a centre by more than 0.05 IQR are flagged SHORT_HISTORY; any other shared or
     test-window-fitted artefact voids the fold.
   - *warm-up parity*: the share of test bars whose causally normalised inputs had less history than training.
3. **Skill tables** (model, persistence, linear, tree, null, positive control; and model-minus-baseline paired CIs),
   against the realised forward return and against the model's own target.
4. **Economic shape**: mean realised forward return per prediction decile (deciles within each fold), gross and net
   of 10 bp, monotonicity and the top-decile net CI. A bar-level view with overlapping holds — not a book.
5. **Skill by view**: band width high/low vs its trailing median, the cross-pair volatility regime, per pair, warm-up
   bars, and the strategy's own candidate bars (if the adapter supplies them).
6. **Training health**: prediction spread (COLLAPSED if near-constant), calibration slope, loss gap / stop epoch if
   the family records them.

Confidence intervals resample **calendar days** (2,000 draws, seed 1), because bars that share a forward window are
not independent. Point estimates are exact.

## Add your own model

You need: a model trained walk-forward, its out-of-sample predictions per fold, and the function that computes its
training target. A worked example that needs neither freqtrade nor MLX is included:

```
PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check.examples.ridge_world /tmp/ridge_world
export MODEL_CHECK_EXAMPLE_DIR=/tmp/ridge_world
PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check all --adapter example_ridge \
    --plan /tmp/ridge_world/plan.json --prereg research/model_check/examples/preregistration_example.json
```

(The `predict` step refuses unless the `--prereg` file is committed and clean in a git repository — copy it into
your repository and commit it first.)

Steps for your own family:

1. **Plan**: a JSON with `run_id`, `base_strategy` and `folds` (each `fold_id`, `train_start`, `train_end`,
   `test_start`, `test_end`; dates in UTC; test rows are `test_start <= date < test_end`).
2. **Adapter**: copy `research/model_check/adapters/example_ridge.py`, rename, `@register("<name>")`, and fill in
   each method (contract: `specs/057-model-check/contracts/adapter.md`):
   - `spec` — task (`regression` / `classification` + traded class), horizon in bars, output heads, input columns;
   - `fold_predictions` / `fold_replay` — stored predictions, and a live re-prediction of the first test days;
   - `frame` / `label` — full-history inputs exactly as the model sees them, and its own target function;
   - `trained_label_agreement` — your target vs the targets training actually used;
   - `scaler_provenance` — every fitted artefact (scalers, PCA, class weights...), shared or per fold, with fit span;
   - `model_key`, `pairs`, `warmup`, `training_records`, `ensure_fold_classes`.
   Import it in `research/model_check/adapters/__init__.py`. Nothing in `research/model_check/core/` changes.
3. **Pre-registration**: copy `examples/preregistration_example.json`, set your model id's eras, commit it.
4. Run `all`, read the card.

The example's model is a ridge regression, so the linear baseline is nearly the same model: a linear model should
only *just* beat its own linear baseline (the example's does, by ~0.005 rank IC, because the baseline is fitted on
every 16th bar). A non-linear model that cannot beat the linear and tree baselines is adding nothing beyond its inputs
— the first card (tgt_raw16 LSTM) showed exactly that.

## Where it has been used

| Model | Card | Verdict | Note |
|---|---|---|---|
| NNPredict tgt_raw16 (LSTM, raw_ind) | `runs/nnpredict__NNP_TGT_RAW16__tgt_raw16/card.md` | MODEL_FAIL | skill CI > 0 both eras (rank IC .059 / .071) but a linear fit on the same inputs beats it early and a small tree matches it; skill positive in low band width |
| NNNC cs_aro (ARO weights; LSTM, 24 indicators; gbb buy class) | `runs/nnnc__NNNC_CS_ARO__cs_aro/card.md` | MODEL_FAIL | AUC vs the 48-bar return .516 / .501 (CI spans chance); own-target AUC .97 = a small tree on the same inputs (the gbb label is mostly the current inputs); top decile +62 bp net early, +16 late (n.s.) |
| NNMT NNMT_LR_RI (one network; trained heads trading, risk, momentum, flow) | `runs/nnmt__NNMT_LR_RI_PreG24__040_mt_lr_ri/card.md` | trading/flow/momentum MODEL_FAIL; risk REFUSED_INSTRUMENT | trading head ≈ cs_aro (.517 / .504; top decile +55 bp early); risk refused because its label is not a forward-return forecast (correct refusal); regime/profit have task weight 0 (untrained) and are not scored |
| NNMT2 mt2b (trading trade/no-trade, vx8–vx192, signal = ATR triple barrier) | `runs/nnmt2__NNMT2_LR_RI_TBA_BT__041_mt2b/card.md` | signal/trading MODEL_FAIL; vx heads REFUSED_INSTRUMENT | signal (barrier) head: own-label AUC only .58 / .59 (a genuinely future label; net ≥ tree > linear) but .49 / .51 vs the 48-bar return; trading head = gbb pattern (own .93 = tree, top decile +54 bp early); vx heads beat linear AND tree on their own labels (the one place the network adds), direction-free so refused vs return |
| NNNC cs_tba (cs_aro's net and inputs; ATR triple-barrier label) | `runs/nnnc__NNNC_CS_TBA__cs_tba/card.md` | MODEL_FAIL | .489 / .505 vs return; own label .55 / .56, no better than a tree (.55 / .56); top decile ≈ 0 net |
| NNNC cs_tbd (as cs_tba, trained on barrier-hit bars only = direction) | `runs/nnnc__NNNC_CS_TBD__cs_tbd/card.md` | MODEL_FAIL | .519 / .506 vs return (CI spans .5); deciles the most monotone of any card (+1.00 / +0.82), top decile +54 bp early (CI > 0), +4 late; own-label score ≈ .51 because its p_buy is P(up | hit) scored on every bar |
| NNMT2 mt2d (mt2b with a direction-only signal head: up/down first on the ATR barrier, timeouts unlabelled) | `runs/nnmt2__NNMT2_LR_RI_TBA_BT_DIR__041_mt2d/card.md` | signal MODEL_FAIL (ties linear/tree); trading MODEL_FAIL; vx REFUSED_INSTRUMENT | first head with return AUC CI above .5 in BOTH eras (.515 / .522) and beating persistence, but linear and tree match it; deciles monotone (+.96 / +1.00), top decile net +20 early (CI > 0), +17 late (CI spans 0); own label (hit bars only) .55 / .57; no longer a vol score (corr atr_norm +.05/+.09 vs mt2b −.58), now mean reversion (corr bb_position −.67); inside the trading head's top decile the high-signal half earns 60 vs 25 bp early, 32 vs −1 late |
| NNMT2 mt2dxa (option 2: mt2d whose signal head also reads 26 cross-asset inputs; other heads drop them) | `runs/nnmt2__NNMT2_LR_RI_TBA_BT_DIR_XA__057_mt2dxa/card.md` | signal MODEL_FAIL (ties linear/tree, which get the same 58 inputs); trading MODEL_FAIL | return AUC .516 / .528 (CI > .5 both eras; mt2d .515 / .522), own label .563 / .585 (mt2d .550 / .565), top decile net +22 / +27 bp (mt2d +20 / +17): the cross-asset inputs add a little, but a linear model on the same inputs gets the same. Standalone vs mt2d (secondary, judge_one): FAIL 31.8 vs 46.1 pp (early −2.3, late −12.0; paired n.s. p .43), i.e. the retrain moved the trading head's entries |
| NNMT2 mt2drs (option 3: mt2d whose signal head is trained on the sign of the 48-bar return, = the card's fwd_ret) | `runs/nnmt2__NNMT2_LR_RI_TBA_BT_DIR_RS__057_mt2drs/card.md` | signal MODEL_FAIL (return CI touches .5 both eras; ties linear); trading MODEL_FAIL | return AUC .522 / .519 (CI .497–.546 / .499–.539; mt2d .515 / .522 with CI > .5), minus linear +.006 / −.009 (n.s.), top decile net +33 / +4 bp (mt2d +20 / +17); p(up) sd ≈ .03, i.e. compressed near .5. Standalone vs mt2d (secondary): FAIL 47.5 vs 46.1 pp (early −2.5, late +4.0; paired n.s. p .93; Sharpe Δ −0.05, maxDD +5.1 pp n.s.) |
| worked example (ridge) | generated by the test | MODEL_PASS | the check's own end-to-end example |

## Training models for a card: the 058 harness

To test whether an architecture can learn a forward-looking label at all (no backtest, minutes per fold), see
[docs/FLH.md](FLH.md): it trains cells itself and cards them through the `flh` adapter.
