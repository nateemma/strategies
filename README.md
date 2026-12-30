# Phil's Custom freqtrade Crypto Trading Strategies (Version 2)

## Disclaimer

These strategies are for educational purposes only.

Do not risk money which you are afraid to lose. USE THE SOFTWARE AT YOUR OWN RISK. THE AUTHORS AND ALL AFFILIATES ASSUME NO RESPONSIBILITY FOR YOUR TRADING RESULTS.

Always start by backtesting, then dry-run for at least a week before going live. A strategy that looks great in backtesting often performs very differently with real, live data — market conditions, slippage, and timing cannot be fully reproduced from historical data.

Do not backtest only in bull markets (e.g., 2020). Include periods of poor performance (e.g., May, Nov, Dec 2021).


> [!IMPORTANT]
> **My studies have led me to conclude that no strategy (that uses signal prediction) is likely to be particularly profitable on US crypto exchanges.** There are two structural reasons:
> 1. **Not enough depth in the order books** — most of the volatility (and therefore the tradeable signal) is concentrated in altcoins with thin volume, so realistic fills erode any edge you find in a backtest.
> 2. **Shorting is not allowed on US exchanges** — the approaches that do look promising rely on leverage/shorting, which I can't run in the USA.
>
> If you live outside the US, see [Outside the US: Binance global](#outside-the-us-binance-global), where both walls are lower.
>
> More details are in the [US spot-market study](us_spot_market_study.md). For what does and does not move results, see
> [What actually affects performance](#what-actually-affects-performance).

Having said that, the better strategies here are actually fairly good, just not great. In backtests after costs, the best one for a US exchange (Kraken) makes about 25 % a year in 2023-24 and 11 % a year in 2025-26, where cash paid 4 to 5 %. It lost about 11 % in 2022, when Bitcoin lost 64 %. These figures are provisional until new data confirms them.

Don't expect to beat simply holding coins in a bull market: Bitcoin rose almost sixfold from January 2023 to December 2024. The advantage shows when the market falls.

"The market" is also a slippery yardstick, because it depends on which coins you happened to hold. Buying the ten coins these strategies trade in equal amounts in December 2024, and holding them to September 2026, would have gained about 155 %. But all of that came from one coin, ZEC, which rose about twentyfold. The other nine each lost between 38 % and 85 %, and Bitcoin lost 19 %.

Many of the other strategies here are experiments, and some of them lose money, so check a family's status notes before using it.


All strategies share a common framework for entry/exit processing, custom exits, and stop-loss logic. There is also a consistent approach to normalization of data. The base framework lives in the _Framework_ directory.

Many of the strategies use Neural Networks (Machine Learning), which requires training the underlying models on lots of data. Even then, I had to implement Generative Adversarial Network (GAN) models to artificially enhance the data because there are simply not enough buy/sell signals to train the stategy models. Even then, many GAN variants do not result in realised improvements. Look in the GANs directory for more info.

I have done a lot of satistical studies on indicators, coins, timeframes, order books, filling problems etc. Those findings are summarised [here](us_spot_market_study.md). The quick summary is that it is unlikely that I can do any better through improved algorithms/models because there just isn't any more information to extract from the data. However, adding shorts does look promising in backtests. I can't run those in the USA, but there is now a strategy for people who can: see [LongShort Family](#longshort-family).

**Current plan and status:** [docs/PLAN.md](docs/PLAN.md) — what is being worked on now, the candidates waiting for fresh data, and how the project got here. Every study's verdict is in the [research log](docs/RESEARCH_LOG.md).

**Outside the US?** See [Outside the US: Binance global](#outside-the-us-binance-global) for how these strategies compare on Binance global, and for a strategy that both buys and shorts there. Backtests only.

Note that, like the rest of the software world, I have been playing with agent-assisted coding, so some of the code might look a little strange. I added a file [AGENT_GUIDE.md](AGENT_GUIDE.md) that should be useful for agents (or humans) looking at the code.

If you use a coding agent (Codex, Claude Code etc) then ask it to read AGENT_GUIDE.md, which will point it to all of the research and testing that I have been doing with Binance US. All of the test code should be in the repo, so your agent should be able to rerun tests and studies if you want to try them on another exchange (or your own strategies). If you are a glutten for punishment, take a look at the research and specs directories, which contain documents for various features and studies.

## Quickstart

There are a bunch of scripts available to help, I recommend using them. Note that I use a Mac so I have to use the zsh shell, but I think most of these will run with bash.

*Download backtest data* (run daily):
```zsh
zsh user_data/strategies/scripts/download.sh -n 720 binanceus
```

*Create scalers for normalization* (only need to do this once for all strategies):
```zsh
zsh user_data/strategies/scripts/test_strat.sh -n 720 -o 30 Framework CreateScalers
```

*Train model* (if not already trained). 

Only need to do this once per strategy, and only if the strategy uses a saved model (which is all of the Neural Network-based strategies). If there is no existing model, the code will automatically train a new one, but you need to use a lot of data for this. 

Note - don't train on the same timeframe that are using for backtesting (use the -o argument)!:
```zsh
zsh user_data/strategies/scripts/test_strat.sh -n 720 -o 30 NNNC NNNCStrategy
```

*Run backtest*:
```zsh
zsh user_data/strategies/scripts/test_strat.sh -n 30 NNNC NNNCStrategy
```

*Plot results*:
This is very useful for assessing a strategy. It produces an html file that you can view in a browser. In the example below, that file would be:

file:///<freqtrade>/user_data/plot/freqtrade-plot-SOL_USDT-15m.html

```zsh
zsh user_data/strategies/scripts/plot_strat.sh -n 30 NNNC NNNCStrategy SOL/USDT
```

*Check Lookahead Bias*:
```zsh
zsh user_data/strategies/scripts/check_bias.sh -n 30 NNNC NNNCStrategy
```

More info below...


## Directories
```
tree -d -L 1
.
├── Anomaly
├── Basket
├── btc_corr
├── config
├── Debug
├── Discriminators
├── docs
├── evaluation
├── Framework
├── Funding
├── GANs
├── hyperopts
├── LongShort
├── MLX
├── NNMT
├── NNNC
├── NNPredict
├── NNWavelet
├── Predictors
├── reference
├── regime
├── research
├── Reversion
├── saved_data
├── scripts
├── SimpleStrategies
├── SimpleTrigger
├── Sklearn
├── specs
├── StateFilters
├── TSPredict
└── utils
```

**Strategies**

- _Anomaly_ — anomaly-detection strategies (autoencoder + GANomaly variants)
- _Basket_ — slow portfolio-rebalancing strategies that hold a basket of coins rather than trading signals; see [Basket/README.md](Basket/README.md)
- _Debug_ — debug/visualisation strategies (all begin with `Debug`)
- _Funding_ — funding-rate carry strategy (`FundingCarry`)
- _LongShort_ — one strategy that buys ten coins and shorts thirty others, for Binance global futures (`NNNC_LongShort`, derived from the NNNC family); see [LongShort Family](#longshort-family) and [LongShort/README.md](LongShort/README.md)
- _NNMT_ — Neural Network Multi-Task classification strategies
- _NNNC_ — Neural Network N-ary (trinary) classification strategies
- _NNPredict_ — Neural Network regression strategies (the model predicts a future gain instead of a class); see [NNPredict Family](#nnpredict-family) and [NNPredict/README.md](NNPredict/README.md)
- _NNWavelet_ — neural networks on wavelet / FFT coefficients
- _reference_ — example strategies from other authors (for learning purposes)
- _Reversion_ — `OversoldReversion`, the rebound counterpart of the momentum basket; see [Reversion/README.md](Reversion/README.md)
- _SimpleStrategies_ — indicator-driven strategies (no ML); each file is a standalone strategy
- _SimpleTrigger_ — model-free trigger strategies (e.g. the `gbb` Bollinger reversion trigger and `breakout_gbb`) on the shared entry framework; also the baseline every model strategy must beat
- _Sklearn_ — sklearn-based classifier strategies (RandomForest, XGBoost, etc.) sharing the NN training/augmentation pipeline
- _StateFilters_ — plotting strategies for the state-space / Koopman filter studies
- _TSPredict_ — time-series prediction strategies using wavelets, FFTs, and DWT. **Status (2026-10-19): no forecasting approach works after costs** (feature 038); see [TSPredict/README.md](TSPredict/README.md) for the findings and references

**Shared code and models**

- _Discriminators_ — "realness" discriminators and autoencoders used to assess GAN samples
- _Framework_ — universal base classes (`BaseStrategy`, `BaseNNStrategy`) and the mixins they compose (`StrategyDiagnostics`, `FeatureNormalizer`, `TrainingEngine`), plus `TrainingSignals`, `CreateScalers` and `ModelKey`
- _GANs_ — GAN implementations + the unified `GANInterface` / `GANBackend` system that wraps them.  See `GANs/README.md` for backend details.
- _MLX_ — Apple MLX neural network components (Mamba, etc.) shared across strategy families
- _Predictors_ — task-type-organized predictor hierarchy (classifiers / regressors, MLX and Keras); see [Predictors/README.md](Predictors/README.md)
- _saved_data_ — saved model files, scalers, and GAN state; models are named by model key (`models/`, `mainline/`), not by strategy name
- _utils_ — shared utility code (classifiers, data manipulation, indicators, wavelets, the entry framework, etc.)

**Configuration, tooling and research**

- _config_ — exchange-specific config files (replaces old per-exchange subdirectories)
- _docs_ — study write-ups and guides (e.g. [docs/BINANCE_GLOBAL.md](docs/BINANCE_GLOBAL.md), [docs/MODEL_CHECK.md](docs/MODEL_CHECK.md), [docs/EXIT_AND_BACKTEST_MECHANICS.md](docs/EXIT_AND_BACKTEST_MECHANICS.md))
- _evaluation_ — the walk-forward fold harness every experiment runs on (`run_folds.py`, fold plans in `evaluation/folds/`); see [evaluation/README.md](evaluation/README.md)
- _hyperopts_ — custom hyperopt loss functions (copy to `user_data/hyperopts` to use)
- _regime_ — the market-phase / regime studies and their entry gate; see [regime/README.md](regime/README.md)
- _research_ — one package per study (screens, arms, judges, verdicts, pre-registrations), e.g. `research/model_check/` (the framework-independent model check)
- _scripts_ — shell scripts for backtesting, hyperopt, dry-run, and live trading
- _specs_ — spec-kit feature specifications, plans and task lists (`specs/NNN-name/`)
- _btc_corr_ — the BTC-behaviour study (does BTC price action predict altcoin returns?); see `btc_corr/FINAL_REPORT.md`

> _**Note**: an older `NeuralNets/` directory used to hold a separate git repo with the NN base classes and scaler storage.  Its contents have been folded into `Framework/` (base classes) and `saved_data/` (scalers).  If you see references to `NeuralNets/` in older docs or branches, treat them as historical._

---

_NOTES_:

- _**BinanceUS**_: I live in the USA, and most exchanges have blocked API access from here. All strategies should work, but you will need to find good parameters for your exchange.

- _**Mac M1**_: My development machine is a Mac M1 laptop. All scripts are written for _zsh_ (the default macOS shell). See [README_MACM1.md](README_MACM1.md) for package notes.

- _**MLX**_: Several strategies use neural network models implemented with Apple's MLX library (similar to PyTorch). Where possible, non-MLX alternatives are provided, but these are harder for me to test consistently. If you need a tensorflow version of a model, just let me know.


## Strategy Class Hierarchy

```
BaseStrategy(StrategyDiagnostics, IStrategy)                       (Framework/)
├── BaseNNStrategy(TrainingEngine, FeatureNormalizer, BaseStrategy)  (Framework/)
│   ├── NNNCStrategy (NNNC/)        – N-ary (trinary) classifiers
│   │   └── NNNC_LongShort (LongShort/) – NNNC longs plus rule-based shorts (futures)
│   ├── NNMTStrategy (NNMT/)        – Multi-task classifiers
│   ├── NNPredictStrategy (NNPredict/) – Regressors (predicted future gain); also mixes in EntryFrameworkMixin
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

## Intro

This folder contains a variety of custom trading strategies for use with the [freqtrade](https://www.freqtrade.io/) framework.

Please read the freqtrade documentation at https://www.freqtrade.io before using this software.

I currently focus on strategies that revolve around one of several approaches:

1. **Time-series prediction** — model expected price behaviour and compare to actual. Buy when the model projects a higher price (above a threshold), sell when it projects lower. Variants use Discrete Wavelet Transforms (DWT), FFTs, and Kalman filters. The DWT variants tend to perform best.

2. **Neural network classification** — trinary classifiers (sell/hold/buy) based on technical indicators. Base class is `BaseNNStrategy` (`Framework/`); per-family subclasses live in `NNNC/` (N-ary), `NNMT/` (multi-task), `Anomaly/`, and `Sklearn/`. Models are trained over long periods and saved under `saved_data/` (see [Model Management](#model-management)).

3. **Neural network regression** — predict the future gain itself (a continuous value) rather than a class, and enter when the prediction is strong and a trigger agrees. Lives in `NNPredict/` (`NNPredictStrategy`, also on `BaseNNStrategy`).

4. **Anomaly detection** — train on historical "normal" (hold) data, then flag anomalous points (unusually high reconstruction error) as buy/sell candidates. Variants use `NNAnomalyClassifier` (autoencoder) and `NNGANomalyClassifier` (GANomaly).

5. **Long and short together** — the neural-network longs plus a fixed shorting rule (no model) on other coins, in one wallet. Lives in `LongShort/`; needs a futures account outside the US.

6. **Simple indicator strategies** — single-indicator or small-combination strategies in `SimpleStrategies/`. Each file is self-contained. I implemented these mostly to get a baseline for expected performance, but also to be able to visualise (through plots) how the various indicators behave so that I can use them in more complex strategies. Do not trade using these strategies!


## Why consistent gains are so hard on a US exchange

Worth reading before you form expectations about any strategy in this repo. None of what follows is
pessimism — it is the summary of a long, mostly-negative research program, written up in
[`us_spot_market_study.md`](us_spot_market_study.md), with the venue survey in
[`regime/EXCHANGE_VENUES.md`](regime/EXCHANGE_VENUES.md).

A real edge does exist here and runs in dry-run bots (no real money). But four walls cap how much of it you can keep, and
they are made of constraints rather than randomness:

**1. There is only so much signal in price data.** Hand-crafted indicators, an 85-indicator battery,
and learned CNNs on raw OHLCV all converge on the same predictability ceiling (Spearman ρ ≈ 0.15 on
forward returns). That is an information limit, not a modelling failure — you cannot out-model it
using the same inputs. Moving it needs *new information*: order flow, funding, on-chain data.

**2. The edge lives where you cannot cheaply trade.** The best signals fire in illiquid moments.
Enforcing realistic fills — capping orders at ~10% of candle volume, rejecting dust — removed ~73%
of one strategy's backtested trades and cut its return from +23.7% to +6.6%. Several apparently
distinct edges turned out to be the same one illiquid coin (ZEC), which is ~36% of trades in the
current acceptance window. Backtests that ignore fill realism flatter every thin-pair result.

**3. No shorting.** The genuinely attractive edges are market-neutral — long/short spreads whose
alpha is hidden behind market beta. On long-only spot you inherit the beta and the thin alpha
drowns in it. This is the single biggest structural difference between a US spot venue and the
offshore leverage venues most published crypto research assumes. Shorting is not easy money either: of
the shorting ideas tested here on Binance global data, most failed, and the one that passed is what
[`LongShort/`](#longshort-family) uses.

**4. You cannot measure small improvements, so you cannot reliably accumulate them.** This is the
subtlest wall and the one that most often fools people. Because walls 2 and 3 force tight entry
filters, the strategy trades rarely — about 100 times in a 12-month evaluation. Bootstrapping the
actual trade-by-trade results, a 12-month return of +9.8% carries a 95% confidence interval of
roughly **±7.6 percentage points**. An entire parameter sweep fits inside that band. So a "2% better"
configuration is indistinguishable from luck, and tuning toward it is fitting noise. Sweeps of two
different parameters across three time windows disagreed about the best value every time.

The practical consequence: strategies here should be judged on large, structural changes — a
mechanism fix, a corrected execution model, a different horizon — not on parameter polishing, which
is unfalsifiable at this sample size. Small consistent gains are not merely hard to *achieve*, they
are hard to *verify*, and unverifiable gains have a habit of evaporating live.

**Which US venue?** (updated 24 December 2026) Binance.US used to be the default here because of its low fees. That
ends on **15 January 2027**, when its near-zero promotion (0 % maker / 0.02 % taker) is replaced by
[tiered fees](https://support.binance.us/en/articles/19013181-updates-to-advanced-spot-trading-fees-effective-january-15-2027).
The backtests in this repo assume 0.10 % a side on Binance.US, so **their results are too optimistic from that date**.

| 30-day volume | Binance.US, most altcoins | Binance.US, SOL / XRP / ETH | Kraken Pro |
|---|---|---|---|
| under $2.5k | 0.50 / 0.90 % | 0.25 / 0.40 % | 0.40 / 0.80 % |
| $10k | 0.35 / 0.75 % | 0.18 / 0.35 % | 0.22 / 0.38 % |
| $50k | 0.15 / 0.30 % | 0.12 / 0.30 % | 0.15 / 0.30 % |
| $100k | 0.10 / 0.20 % | 0.10 / 0.15 % | 0.12 / 0.25 % |

Fees are maker / taker, per side. Kraken also gives its lower tiers for assets held ($20k in the account gets the $10k row).

**Kraken now looks like the better venue for these strategies**, mainly because its order books were about 50 times
deeper when surveyed. Its fees are lower at small volumes on most altcoins; Binance.US is slightly cheaper from about
$100k a month, but its thin books make trades of that size hard to fill. Backtests with a $10k wallet, in % a year
(early 2023-24 / late 2025-26):

- Best Binance.US book at the new fees: 24.6 / 6.7, *before* spread and price impact (it was 39.9 / 20.4 at 0.10 %).
  The reference book falls to 9.0 / −1.0.
- Kraken book with volatility sizing, with fees, spread and fill limits included: 19.3 / 6.9, or 22.2 / 8.0 with a $25k
  wallet. A version with stronger sizing (study 104) has since done better, 25.1 / 11.2 against 20.9 / 7.5 before fill
  limits. Both are provisional until their blind test in 2027.

So the late half is about level even before Binance.US's spread is counted, and neither venue is an easy win. Details:
study 098 in the [research log](docs/RESEARCH_LOG.md). The other US venues each failed on a missing feature or on ZEC
coverage when surveyed in September ([survey](regime/EXCHANGE_VENUES.md)).


### Outside the US: Binance global

I can't trade Binance global from the US, so everything here is a backtest on its public price data. I will not have live results.

**The Kraken books do better there**, mostly because fees are lower ([full report](docs/BINANCE_GLOBAL.md), spot prices).
The two binance.us books do not carry over as well: they lost 31 % and 55 % there in 2022. In % a year on a $10k wallet, after costs, *early* = 2023-24, *late* = 2025-26:

| Book | Binance global, early / late | Kraken, early / late | 2022, Binance global / Kraken |
|---|---|---|---|
| Kraken baseline (`g03`) | 31.1 / 14.5 | 11.3 / −1.6 | −14.5 % / −46.9 % |
| + crash hold, maker entries, smaller stakes in a bear market | 32.6 / 12.1 | 13.5 / 3.4 | −7.4 % / −13.5 % |
| + maker exits and stronger volatility sizing | 43.9 / 23.7 | 25.1 / 11.2 | −4.0 % / −11.4 % |

**Adding shorts does better again.** On Binance global futures, without leverage (study 122):

| | 2022 | Early | Late | Largest fall |
|---|---|---|---|---|
| Longs and shorts together | +46.5 % | +57.0 | +19.5 | 12.2 % |
| Longs alone | −3.0 % | +33.3 | +12.3 | 11.1 % |

Treat these as provisional. All of these years had been studied before, and the late half leans on one month: without
October 2025, longs and shorts together make 6.8 % a year. A paper test on new days started on 28 December 2026, with a
preliminary look in April 2027 and the first full reading in July. To run it yourself, see [LongShort Family](#longshort-family).

### What actually affects performance

A rough ranking of the things that can be changed, from the studies in this repo (December 2026). The figures come
from different books, venues and periods, and most are backtests, so read them as sizes, not as a league table. The
evidence for most rows is in the [research log](docs/RESEARCH_LOG.md). *Early* = 2023-24, *late* = 2025-26.

| Factor | Effect here | Evidence |
|---|---|---|
| **Market regime** | Very large | The Kraken book with maker entries and exits, before volatility sizing, makes 16.0 %/yr early, 3.6 %/yr late, and loses about 14 % in 2022 |
| **Fees and fill type** | Very large | The same book earns about 14 %/yr late before costs; costs take about 10 of that |
| **Entry gates** | Large | Keeping the quality guards (volume, ADX, ATR, band width) was worth +18.5 points in one study |
| **Exit mechanics** | Large | Turning off a trailing stop that was applied twice: +4.5 points on NNNC, +12 on NNMT |
| **Position sizing** | Medium to large, unconfirmed | Using the ARO model to set stakes: +8.5 points on the same entries, but only a tie on the first blind fold. Larger stakes on more volatile entries: +4.9 / +3.9 points a year on Kraken (early / late), and a stronger version +4.2 / +3.7 more, provisional |
| **Adding shorts** (Binance global only) | Large, unconfirmed | Next to the longs: +49.6 points in 2022, +23.8 / +7.3 points a year (early / late). Other shorting ideas mostly failed |
| **Exchange data, liquidity** | Medium | Limits stake size; about half the 15m bars are filler on several binance.us pairs. Sizing on order-book depth: +12 points, not a blind test |
| **Exit parameters** | Small to medium | Most stop tuning found nothing. A model that decides when to hold past the take-profit: +1.6 / +1.3 points a year (early / late), provisional |
| **Pair choice** | No gain found | On binance.us, newly selected pairs failed in the late half; on Kraken, the liquid pairs not yet traded earned early (about +17 %/yr) and lost late (about −3.5). The most volatile liquid pairs, with retrained models: 23.6 early but only 0.4 late |
| **Labels** | Usually small | A fix that added 77 % more labels left the trades identical in two of three windows. A higher label threshold helped the late half on Kraken (+2.6 to +3.7 points a year) |
| **Indicators** | Small | Going from 24 to 17 features cost nothing in validation; 17 new inputs added nothing stable |
| **Model architecture** | Very small | The top 13 model types tied |
| **Normalization** | None if correct, costly if wrong | One mismatch between training and prediction cost about 1.5 points |

How they fit together: data and labels set what can be learned; gates decide which trades happen; sizing and exits
decide how much each trade earns; costs decide how much of it you keep; and the market regime sits over all of it.

## Neural Network Strategies

### Model Management

Neural net strategies train a model on first run and save it; subsequent runs load it. Weights are found by a **model key** (a hash of everything that shapes them), not by class name, so a variant that changes only exits, guards or thresholds reuses its parent's weights (`Framework/ModelKey.py`; details in `AGENT_GUIDE.md`, "Model keys"):

- **Walk-forward folds and arms** pin their training window and live under `saved_data/models/<prefix>__<hash>/`; the key includes the pairs, window and seed.
- **Mainline strategies** (any class that pins no training window — the ones you would dry-run or trade) live under `saved_data/mainline/<prefix>__<shape hash>/`. The name ignores the pairs, window and seed, so a dynamic pairlist finds them, but still changes with every weight-shaping parameter (e.g. the label gains and horizon). A dry or live run with no weights refuses rather than training.

To see where a strategy's weights are: `../../.venv/bin/python -m Framework.ModelKey where --strategy <Class> --config <config>` (run from `user_data/strategies`). To reuse weights trained under a fixed pairlist for a mainline strategy: `… adopt-mainline` with the same arguments. To retrain: delete that directory (or use `test_strat.sh -f`).

When training, use a long timerange (at least 1 year). Use the training config:

```
zsh user_data/strategies/scripts/test_strat.sh NNNC NNNC_CGP -c config/config_binanceus_train.json
```

### Scalers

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

### GAN Data Augmentation

Neural net strategies suffer from severe class imbalance (many more holds than buys/sells). GANs generate synthetic minority-class samples to improve training.

GAN models are created by running one of the `Create*GAN*` strategies in `GANs/` (e.g. `CreateWGAN`, `CreateMTWGAN`, `CreateCtabGanPlus`) under freqtrade backtesting.  All GAN types share a single save layout: `saved_data/<StrategyName>/GANs/<gan_type>/` (or `GANs_PCA/<gan_type>/` for PCA-reduced strategies).  The convention lives in `GANs/paths.py::gan_save_path` — every consumer goes through it.

Strategies consume a GAN by setting `gan_type = GANType.X` on the class.  The base class then loads the model, validates its persisted metadata against the strategy's current thresholds / training_type / etc., and dispatches class balancing through `GANs.balance.balance_single_task` (single-task types) or `balance_multi_task` (multi-task types).  Metadata mismatches raise `GANMetadataMismatchError` with a per-key diff so threshold drift between strategy and saved GAN is surfaced loudly rather than silently masked.

Internally, every GAN type is wrapped by a `GANBackend` subclass (in `GANs/backends/`) so the `fit / generate / save / load` lifecycle is uniform across types and across MLX/TF backends.  Adding a new variant of an existing type is a one-class change in `GANs/`; adding a genuinely new GAN type means a new `GANBackend` in `GANs/backends/`.  See `GANs/README.md` for backend details and `GANs/tests/` for the contract tests.

**Multi-task caveat:** extensive testing found that GAN augmentation does *not* improve the multi-task (NNMT) strategies — it ties or loses in every configuration I tried (fidelity fixes, entropy selection, moment-matching, conditioning cleanup). It's a utility problem, not a fidelity one. For single-task (NNNC) models, the later re-tests found no clear difference either way. The mechanistic write-up is in `GANs/README.md`.

### NNNC Family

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

### LongShort Family

`LongShort/` holds one strategy, `NNNC_LongShort`, built on the NNNC reference book. It trades **Binance global USDT
futures** without leverage, so it can't be used from the US.

- **Longs:** ten coins, with the NNNC entry rules, model and exits, using the best settings found so far.
- **Shorts:** thirty other coins, by a fixed rule without a model: short a coin that is near its 7-day low and still
  falling, then close it 8 % lower, 4 % higher, or after five days.
- **One wallet:** each coin belongs to one side only, and whichever trade comes first gets the money.

It learns its own thresholds when you train it, so you can download data, train and run it by following
[LongShort/README.md](LongShort/README.md). Expect less than the backtest figures above: on the long side alone, learned
thresholds made 20.7 % a year in the late half where my hand-set ones made 30.4 %. I could not test a dry run, because
Binance global blocks access from here. The design is in `specs/122-long-short-class/`.

### NNMT Family

`NNMT/` uses multi-task classification — the model predicts several variables simultaneously, which reduces overfitting. Variants follow the same naming pattern as NNNC.

**Status (040, 2026-10-24):** on the 15-fold harness NNMT trails the NNNC books (best arm, NNMT_LR_RI + 24 h grace, 40.9 pp vs `cs_aro` 60.0), the auxiliary heads do not rank trades, and multi-task training shows no measurable benefit; no default changed. See `NNMT/README.md` and `research/nnmt/report.md`.

### NNPredict Family

`NNPredict/` holds the regression counterpart of NNNC: the model predicts a **continuous future gain** (in ATR
units, clipped and scaled to ±1) over a horizon `H`, not a sell/hold/buy class. Details in
[NNPredict/README.md](NNPredict/README.md).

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
  - 057 model check ([docs/MODEL_CHECK.md](docs/MODEL_CHECK.md)): the tgt_raw16 model has real out-of-sample skill
    in both eras (rank IC ≈ 0.06–0.07 vs the realised 16-bar return; the top prediction decile clears 10 bp in both)
    but a linear model and a small tree on the same inputs match it (`MODEL_FAIL` by the pre-registered bar). A
    follow-up diagnosis found the entry's rolling-z buy rule keeps the *weaker* half of the model's best bars and the
    exits give back ~18 bp/trade versus a 16-bar hold. A fixed-cut entry (q90) then passed in the late half but was not
    significant early, and waits for a blind test in 2027 (`research/entry_q90/`).

### Model check (any family)

Before backtesting a new model's arms, `python -m research.model_check all --adapter <family> --plan <plan>` scores
its out-of-sample predictions with no trading framework at all — against persistence, linear and tree baselines on
the same inputs, with null and positive-control self-checks — and gives a pre-registered verdict. It ships with a
worked example for models outside this repo. Guide: [docs/MODEL_CHECK.md](docs/MODEL_CHECK.md).

### Anomaly Family

`Anomaly/` trains on "normal" (hold) data and treats high-reconstruction-error points as buy/sell candidates. `NNGANomalyStrategy` uses GANomaly for better anomaly generation.

## Reference repositories

Strategies I either used or learned from:

- https://github.com/freqtrade/freqtrade-strategies
- https://github.com/i1ya/freqtrade-strategies
- https://github.com/ntsd/freqtrade-configs
- https://github.com/froggleston/cryptofrog-strategies
- https://github.com/werkkrew/freqtrade-strategies
- https://github.com/brookmiles/freqtrade-stuff
- https://github.com/hansen1015/freqtrade_strategy/blob/main/heikin.py
- https://github.com/Foxel05/freqtrade-stuff

## Setting Up Your Configuration

See the [freqtrade docs](https://www.freqtrade.io/en/stable/configuration/) for generic instructions.

Config files are now kept in the `config/` directory:

- `config/config_<directory>.json` — static pairlist config for backtesting/hyperopt
- `config/config_<directory>_short.json` — futures/short config
- `config/config_<directory>_download.json` — download-only config
- `config/config_<directory>_train.json` — long-range training config for NN models

Do **not** put API keys or passwords in any of these files. Keep those in a separate config at the project root that is not committed to git.

### Configuration for Short Strategies

*_Note_*: I can't trade futures from the US, so I can't verify the older short configs. Sorry! The maintained option is
`NNNC_LongShort` with `config/config_longshort.json` (see [LongShort Family](#longshort-family)), which I can only backtest.

Short trading requires futures mode. Add to your config:

```json
"trading_mode": "futures",
"margin_mode": "isolated",
```

To list available pairs for futures trading:

```
freqtrade list-pairs --exchange <directory> --trading-mode futures
```

Filter to USDT pairs with leverage > 1:

```
freqtrade list-pairs --exchange binance --trading-mode futures | grep USDT | awk '$16>1 {print "\""$4"\","}'
```

## Downloading Test Data

Most strategies need 5m, 15m, and 1h data. Some also use 1d and BTC/USDT:

```
freqtrade download-data --timerange=<timerange> -c <config> -t 5m 15m 1h 1d
```

Or use the script (defaults to last 180 days):

```
zsh user_data/strategies/scripts/download.sh [<directory>]
```

For futures/short data:

```
zsh user_data/strategies/scripts/download.sh --short [<directory>]
```

## Generating a Pairlist

VolumePairlist does not work for backtesting or hyperopt. Generate a static pairlist with:

```
freqtrade test-pairlist -c <real_config>
```

Copy the output into your test config's `pair_whitelist`. Change single quotes to double quotes.

## Backtesting

```
freqtrade backtesting -c <config> --strategy-path <path> --strategy <strategy> --timerange=<timerange>
```

Or:

```
zsh user_data/strategies/scripts/test_strat.sh <directory> <strategy>
```

To test a whole group of strategies matching a pattern:

```
zsh user_data/strategies/scripts/test_group.sh <directory> <pattern>
```

e.g., `test_group.sh NNNC "NNNC_CGP_MLX*"` — supports shell wildcards.

**Lookahead bias**: If you see suspiciously high backtest results (100%+), your strategy is likely using future data. Use rolling operations or TA-lib functions to avoid this. See [freqtrade docs on common mistakes](https://www.freqtrade.io/en/latest/strategy-customization/#common-mistakes-when-developing-strategies).

**Bias check**: Use the `check_bias.sh` script to run the freqtrade lookahead-bias detector on a strategy:

```
zsh user_data/strategies/scripts/check_bias.sh <directory> <strategy>
```

## Plotting Results

```
freqtrade plot-dataframe --strategy-path <path> --strategy <strategy> -p BCH/USD --timerange=<timerange> --indicators1 ema5 ema20 --indicators2 mfi
```

Or use the script:

```
zsh user_data/strategies/scripts/plot_strat.sh <directory> <strategy> [<pair>]
```

Output goes to `user_data/plot/`. Open the HTML file in a browser — it's interactive.

## Hyper-Parameter Optimisation

```
freqtrade hyperopt -c <config> --strategy-path <path> --strategy <strategy> --spaces <space> --hyperopt-loss <loss> --timerange=<timerange>
```

Or:

```
zsh user_data/strategies/scripts/hyp_strat.sh -s "buy sell roi" <directory> <strategy>
```

To hyperopt a group of strategies:

```
zsh user_data/strategies/scripts/hyp_group.sh <directory> <pattern>
```

**Optimised parameters** are written to a `.json` file matching the strategy (e.g. `NNNC_CGP.py` → `NNNC_CGP.json`). These override the Python defaults, so if parameter changes aren't taking effect, check the json file.

### Stoploss

I typically do _not_ optimise for stoploss — I set it manually to 10% (`-0.1`). Optimising stoploss tends to give better backtest numbers but worse real-world results: one losing trade with a large stoploss wipes out many winners.

The NN strategies (NNNC/NNMT) add a **first-hour stop-loss grace period** — `stoploss_grace_hours` and `stoploss_grace_level`, both hyperopt-tunable in the `sell` space. The stop stays wide for the first few hours so trades aren't stopped out on entry noise, then tightens to the normal (ATR-adaptive) stop.

## Hyperopt Loss Functions

Custom loss functions are in the `hyperopts/` directory. Copy them to `<freqtrade>/user_data/hyperopts/` to use them.

| Loss Function                 | Description                                                                  |
|-------------------------------|------------------------------------------------------------------------------|
| `ExpectancyHyperOptLoss`      | Optimises primarily on Expectancy (projected profit per trade)               |
| `OnlyExpectancyHyperOptLoss`  | Optimises purely on Expectancy, ignoring other metrics                       |
| `PEDHyperOptLoss`             | Optimises equally on Profit, Expectancy, and Duration                        |
| `WeightedProfitHyperOptLoss`  | Optimises primarily on profit, with secondary metrics                        |
| `QuickProfitHyperOptLoss`     | Like WeightedProfit but prioritises short trade duration                     |
| `WinHyperOptLoss`             | Optimises primarily on Win/Loss ratio                                        |
| `MarketHyperOptLoss`          | Win/Loss-based loss adjusted for market conditions                           |
| `MedianProfitHyperOptLoss`    | Optimises on median profit per trade (more robust to outliers)               |
| `WalletCalmarHyperOptLoss`    | Return against drawdown of the whole wallet; for the basket strategies       |

All functions require a minimum number of trades and a minimum win/loss ratio. I generally use `ExpectancyHyperOptLoss`.

Example:

```
zsh user_data/strategies/scripts/hyp_strat.sh -l ExpectancyHyperOptLoss binanceus NNNC_CGP
```

## Scripts Reference

See `scripts/README.md` for the canonical list. The most commonly used scripts are:

| Script                      | Description                                                                                    |
|-----------------------------|------------------------------------------------------------------------------------------------|
| `download.sh`               | Downloads candle data for an exchange (defaults to all exchanges, last 180 days)               |
| `safe_download.sh`          | Like download.sh but skips pairs that already have recent data                                 |
| `test_strat.sh`             | Tests an individual strategy for the specified exchange                                        |
| `test_group.sh`             | Tests all strategies matching a glob pattern; summarises results                               |
| `test_monthly.sh`           | Runs test_group.sh over the past 6 months; shows average performance and ranks strategies      |
| `hyp_strat.sh`              | Runs hyperopt on an individual strategy                                                        |
| `hyp_group.sh`              | Runs hyperopt on a group of strategies matching a pattern                                      |
| `hyp_leveraged.sh`          | Runs hyperopt for leveraged/futures strategies                                                 |
| `check_bias.sh`             | Runs the freqtrade lookahead-bias detector on a strategy                                       |
| `plot_strat.sh`             | Generates an interactive plot for a strategy and pair                                          |
| `dryrun_strat.sh`           | Dry-runs a strategy on the specified exchange                                                  |
| `run_strat.sh`              | Runs a strategy live on the specified exchange                                                 |
| `cleanup.sh`                | Removes old files from user_data subdirectories (default: older than 30 days)                  |
| `install_packages.sh`       | Installs required Python packages for the strategies                                           |
| `update_python.sh`          | Updates Python packages to latest compatible versions                                          |

All scripts accept `-h` for help.

## Dry Runs

```
freqtrade trade --dry-run --strategy-path <path> --strategy <strategy>
```

Or:

```
zsh user_data/strategies/scripts/dryrun_strat.sh -p <port> <directory> <strategy>
```

The `-p` flag is needed when running multiple strategies on the same exchange (requires a matching `config_<directory>_<port>.json`).

If you have freqUI installed, monitor trades at http://127.0.0.1:8080/.

## Live Trading

**Never go live without at least a week of dry-run on real data.**

```
freqtrade trade --strategy <strategy>
```

Or:

```
zsh user_data/strategies/scripts/run_strat.sh -p <port> <directory> <strategy>
```

_Your computer must be synced to an NTP time source for live trading._
