# Architecture guide

How the code fits together: the classes, the saved models and scalers, GAN augmentation, and the neural-network families in detail. For results, see the [main README](../README.md).

**Contents:** [Strategy Class Hierarchy](#strategy-class-hierarchy) · [Model Management](#model-management) · [Scalers](#scalers) · [GAN Data Augmentation](#gan-data-augmentation) · [NNNC Family](#nnnc-family) · [NNMT Family](#nnmt-family) · [NNPredict Family](#nnpredict-family) · [Anomaly Family](#anomaly-family) · [Model check (any family)](#model-check-any-family)

## Strategy Class Hierarchy

```
BaseStrategy(StrategyDiagnostics, IStrategy)                       (Framework/)
├── BaseNNStrategy(TrainingEngine, FeatureNormalizer, BaseStrategy)  (Framework/)
│   ├── NNNCStrategy (NNNC/)        – N-ary (trinary) classifiers
│   │   ├── NNNC_Kraken (NNNC/)      – the best Kraken book, with numbers learned at training
│   │   ├── NNNC_BinanceUS (NNNC/)   – the best Binance.US book, with numbers learned at training
│   │   └── NNNC_LongShort (LongShort/) – NNNC longs plus rule-based shorts (futures)
│   ├── NNMTStrategy (NNMT/)        – Multi-task classifiers
│   │   └── NNMT_Width (NNMT/)       – NNMT's width book, with numbers learned at training
│   ├── NNPredictStrategy (NNPredict/) – Regressors (predicted future gain); also mixes in EntryFrameworkMixin
│   │   └── NNPredict_Width (NNPredict/) – NNPredict's band-width filter book, with a cut learned at training
│   ├── NNAnomalyStrategy (Anomaly/) – Anomaly detection
│   └── SklearnStrategy (Sklearn/)  – sklearn classifiers (RF, XGBoost, …)
├── SimpleStrategy (SimpleStrategies/)
└── TSPredict (TSPredict/)          – Wavelet/FFT/DWT regression
```

`BaseStrategy` provides the universal boilerplate: ROI tables, stop-loss, trailing stops, `custom_exit`, guard conditions, and `DataframePopulator` integration. `bot_start()` (freqtrade's one-time-init hook) handles environment setup, hyperopt-parameter printing, and shared utility instantiation; `iteration_init()` runs per-iteration scaler reset.

`BaseNNStrategy` adds the full ML pipeline, decomposed into focused mixins (composed in MRO order — mixin first) rather than one monolithic class:

- **`StrategyDiagnostics`** (mixed into `BaseStrategy`) — all classification-assessment / probability-distribution / correlation printing. Pure diagnostics; no effect on training or trading.
- **`FeatureNormalizer`** — the feature-selection + normalization layer: the `include_list` / `pre_normalized_columns` / `one_hot_columns` feature lists, scaler + PCA state and persistence, and every method that consumes them (`rolling_dataframe_normalise`, `normalise_for_gan`, `clean_for_tensor`, `apply_pca`, `get_normalized_size`, …). A generic engine — list *contents* are overridable class attributes the families set. (Actual indicator *computation* lives in `utils/DataframePopulator`.)
- **`TrainingEngine`** — the whole training pipeline: `prepare_training_data`, `get_training_class_weights`, `train_model`, the markov-smoothing helpers, GAN augmentation (`enhance_training_data` single-task + `preprocess_training_data` multi-task, routing through `GANs.balance.balance_single_task` / `balance_multi_task` by `gan_type`), and `maybe_train` (the classifier-setup + multi-pair-aggregation + training trigger that `populate_indicators` delegates to).

`BaseNNStrategy` itself retains the freqtrade lifecycle hooks, label generation, prediction, and entry/exit wiring. Family bases (`NNNCStrategy`, `NNMTStrategy`, etc.) wire in the family-specific classifier factory and label format.

Subclasses add family-specific logic and need only override a small number of methods.

> _**Note**: an older `NeuralNets/` directory used to hold a separate git repo with the NN base classes and scaler storage.  Its contents have been folded into `Framework/` (base classes) and `saved_data/` (scalers).  If you see references to `NeuralNets/` in older docs or branches, treat them as historical._

## Model Management

Neural net strategies train a model on first run and save it; subsequent runs load it. Weights are found by a **model key** (a hash of everything that shapes them), not by class name, so a variant that changes only exits, guards or thresholds reuses its parent's weights (`Framework/ModelKey.py`; details in `AGENT_GUIDE.md`, "Model keys"):

- **Walk-forward folds and arms** pin their training window and live under `saved_data/models/<prefix>__<hash>/`; the key includes the pairs, window and seed.
- **Mainline strategies** (any class that pins no training window — the ones you would dry-run or trade) live under `saved_data/mainline/<prefix>__<shape hash>/`. The name ignores the pairs, window and seed, so a dynamic pairlist finds them, but still changes with every weight-shaping parameter (e.g. the label gains and horizon). A dry or live run with no weights refuses rather than training.

To see where a strategy's weights are: `../../.venv/bin/python -m Framework.ModelKey where --strategy <Class> --config <config>` (run from `user_data/strategies`). To reuse weights trained under a fixed pairlist for a mainline strategy: `… adopt-mainline` with the same arguments. To retrain: delete that directory (or use `test_strat.sh -f`).

When training, use a long timerange (at least 1 year). Use the training config:

```
zsh user_data/strategies/scripts/test_strat.sh NNNC NNNC_CGP -c config/config_binanceus_train.json
```

## Scalers

Before running NN strategies for the first time, create the scalers:

```
freqtrade backtesting -c config/config_binanceus.json --strategy-path user_data/strategies/Framework --strategy CreateScalers --timerange=20230101-
```

or:

```zsh
zsh user_data/strategies/scripts/test_strat.sh -n 720 -o 30 Framework CreateScalers
```

Scaler files are stored in `saved_data/`.

It turns out that normalization of data is very, very important for any kind of model-based strategy. The data passed to the models cannot have pair-specific data (like price or volume), and the data must be consistently scaled across pairs. Because of this, I spent a lot of time tweaking which indicators are passed into the models. Also, using several indicators which essentially have the same information confuses the models, so I have trimmed down redundant indicators where possible. If you are interested, look at `Debug/DebugDfAnalyse.py` to see how I assess the indicators.

So, do *not* just blindly throw indicators into the dataframe, it will mess up the models. Also, if you do add anytghing, you will need to update the notrmalization code, regenerate the scalers and retrain the GAN and strategy models.

## GAN Data Augmentation

Neural net strategies suffer from severe class imbalance (many more holds than buys/sells). GANs generate synthetic minority-class samples to improve training.

GAN models are created by running one of the `Create*GAN*` strategies in `GANs/` (e.g. `CreateWGAN`, `CreateMTWGAN`, `CreateCtabGanPlus`) under freqtrade backtesting.  All GAN types share a single save layout: `saved_data/<StrategyName>/GANs/<gan_type>/` (or `GANs_PCA/<gan_type>/` for PCA-reduced strategies).  The convention lives in `GANs/paths.py::gan_save_path` — every consumer goes through it.

Strategies consume a GAN by setting `gan_type = GANType.X` on the class.  The base class then loads the model, validates its persisted metadata against the strategy's current thresholds / training_type / etc., and dispatches class balancing through `GANs.balance.balance_single_task` (single-task types) or `balance_multi_task` (multi-task types).  Metadata mismatches raise `GANMetadataMismatchError` with a per-key diff so threshold drift between strategy and saved GAN is surfaced loudly rather than silently masked.

Internally, every GAN type is wrapped by a `GANBackend` subclass (in `GANs/backends/`) so the `fit / generate / save / load` lifecycle is uniform across types and across MLX/TF backends.  Adding a new variant of an existing type is a one-class change in `GANs/`; adding a genuinely new GAN type means a new `GANBackend` in `GANs/backends/`.  See `GANs/README.md` for backend details and `GANs/tests/` for the contract tests.

**Multi-task caveat:** extensive testing found that GAN augmentation does *not* improve the multi-task (NNMT) strategies — it ties or loses in every configuration I tried (fidelity fixes, entropy selection, moment-matching, conditioning cleanup). It's a utility problem, not a fidelity one. For single-task (NNNC) models, the later re-tests found no clear difference either way. The mechanistic write-up is in `GANs/README.md`.

## NNNC Family

`NNNC/` contains N-ary (trinary: sell/hold/buy) classifiers. Variants differ by model architecture:

| Variant             | Architecture            |
|---------------------|-------------------------|
| `NNNCStrategy`      | Base (MLP)              |
| `NNNC_CGP`          | Base, with CTAB-GAN+ enhancement |
| `NNNC_CGP_LSTM2`    | LSTM                    |
| `NNNC_CGP_GRU`      | GRU                     |
| `NNNC_CGP_CNN`      | 1D CNN                  |
| `NNNC_CGP_Transformer` | Transformer          |
| `NNNC_CGP_Attention`| Multi-head attention    |
| `NNNC_CGP_TCN`      | Temporal Convolutional  |
| `NNNC_CGP_VAE`      | Variational Autoencoder |
| `NNNC_CGP_Wavenet`  | WaveNet                 |
| `NNNC_CGP_MLX_*`    | Apple MLX variants      |

**Reference book (2026-10-19): `NNNC_CS_ARO` (`cs_aro`).** Research found that, among the gbb
trigger's candidates, the models mostly sort on Bollinger band width, so the reference book enters
on the gbb rule plus a per-fold `bb_width` cut (the "width book", `NNNC/_width_book.py`) and uses
the ARO model (`NNNC_A_Raw_Open`) only to size stakes, capital-neutrally (`NNNC/_width_sizer.py`).
It beats the width book by +8.5 pp on the same trades (provisional). New NNNC experiments are judged
against it, and `research/live_pnl/live_fold.py` builds a cs_aro live fold by default (`--book aro`
for the plain model book). The larger-stake variant `cs_aro_all3k` scores higher in backtests but is
not the default until slippage is measured (feature 036). See `AGENT_GUIDE.md`, "Current state".

## NNMT Family

`NNMT/` uses multi-task classification — the model predicts several variables simultaneously, which reduces overfitting. Variants follow the same naming pattern as NNNC.

**Status (040, 2026-10-24):** on the 15-fold harness NNMT trails the NNNC books (best arm, NNMT_LR_RI + 24 h grace, 40.9 pp vs `cs_aro` 60.0), the auxiliary heads do not rank trades, and multi-task training shows no measurable benefit; no default changed. See `NNMT/README.md` and `research/nnmt/report.md`.

## NNPredict Family

`NNPredict/` holds the regression counterpart of NNNC: the model predicts a **continuous future gain** (in ATR
units, clipped and scaled to ±1) over a horizon `H`, not a sell/hold/buy class. Details in
[NNPredict/README.md](../NNPredict/README.md).

- **Models**: `NNPredictStrategy` (`EntryFrameworkMixin` + `BaseNNStrategy`) with regressor back ends in
  `NNPredict/NNPredictRegressor*.py` and `Predictors/`. The current base, `NNPredict_LSTM_RawInd`, is a plain MLX LSTM
  (16-bar sequences) on the `raw_ind` input set: the shared 24 indicators, NNPredict's `current_gain` /
  `recent_gain`, and the 8 causal raw-OHLCV inputs added for NNNC/NNMT (`NNPredict/_inputs.py`). Ridge, Coeff
  (wavelet) and multi-horizon variants exist too. `NNP_TGT_RAW16` (the 16-bar raw-return target,
  `NNPredict/_zlema_target.py`) is the model the 056/057 studies use.
- **Entry**: the model's buy signal (a per-pair rolling z-score of the prediction plus a rolling magnitude floor)
  **and** the gbb trigger (`ENTRY_MODE = "trigger_and_model"`, adopted in 039).
- **Status (2026-11-17)**:
  - 039: standalone, every NNPredict model loses; the gbb gate lifts the LSTM book from −12.7 to +29.7 pp, but on the
    reference trigger book's exits the gbb trigger alone beats model-AND-gbb, and NNPredict's best use then was as a
    stake sizer (feature 039, `research/nnpredict/report.md`).
  - 056: on a stake-150 book, a bb_width filter passes in both eras, and a cross-pair volatility gate and a
    post-loss up-size improve the early era strongly but miss significance late; the blind f15 fold was negative.
  - 057 model check ([docs/MODEL_CHECK.md](MODEL_CHECK.md)): the tgt_raw16 model has real out-of-sample skill
    in both eras (rank IC ≈ 0.06–0.07 vs the realised 16-bar return; the top prediction decile clears 10 bp in both)
    but a linear model and a small tree on the same inputs match it (`MODEL_FAIL` by the pre-registered bar). A
    follow-up diagnosis found the entry's rolling-z buy rule keeps the *weaker* half of the model's best bars and the
    exits give back ~18 bp/trade versus a 16-bar hold. A fixed-cut entry (q90) then passed in the late half but was not
    significant early, and waits for a blind test in 2027 (`research/entry_q90/`).

## Anomaly Family

`Anomaly/` trains on "normal" (hold) data and treats high-reconstruction-error points as buy/sell candidates. Variants use `NNAnomalyClassifier` (an autoencoder) or `NNGANomalyClassifier` (GANomaly); `NNGANomalyStrategy` uses GANomaly for better anomaly generation.

## Model check (any family)

Before backtesting a new model's arms, `python -m research.model_check all --adapter <family> --plan <plan>` scores
its out-of-sample predictions with no trading framework at all — against persistence, linear and tree baselines on
the same inputs, with null and positive-control self-checks — and gives a pre-registered verdict. It ships with a
worked example for models outside this repo. Guide: [docs/MODEL_CHECK.md](MODEL_CHECK.md).
