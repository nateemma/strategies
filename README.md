# Phil's Custom freqtrade Crypto Trading Strategies (Version 2)

Custom trading strategies for the [freqtrade](https://www.freqtrade.io/) framework, together with the studies behind them. Please read the freqtrade documentation before using this software.

## Disclaimer

These strategies are for educational purposes only.

Do not risk money which you are afraid to lose. USE THE SOFTWARE AT YOUR OWN RISK. THE AUTHORS AND ALL AFFILIATES ASSUME NO RESPONSIBILITY FOR YOUR TRADING RESULTS.

Always start by backtesting, then dry-run for at least a week before going live. A strategy that looks great in backtesting often performs very differently with real, live data — market conditions, slippage, and timing cannot be fully reproduced from historical data.

Do not backtest only in bull markets (e.g., 2020). Include periods of poor performance (e.g., May, Nov, Dec 2021).

## Highlights

- **The better strategies are fairly good, just not great.** The best one for a US exchange makes about 25 % a year in 2023-24 and 11 % in 2025-26 in backtests after costs, and lost about 11 % in 2022. → [How good are the strategies?](#how-good-are-the-strategies)
- **US exchanges limit what is possible.** Their order books are thin and they don't allow shorting. → [Why consistent gains are so hard on a US exchange](#why-consistent-gains-are-so-hard-on-a-us-exchange)
- **Kraken now looks like the better US venue** for these strategies, because Binance.US raises its fees on 15 January 2027. → [Which US venue?](#which-us-venue)
- **The market itself, costs, entry gates and exits matter most.** The choice of model matters very little. → [What actually affects performance](#what-actually-affects-performance)
- **Outside the US there are more options.** The Kraken books do better on Binance global, and one strategy there both buys and shorts. Backtests only. → [Outside the US: Binance global](#outside-the-us-binance-global)
- **What is happening now:** the [plan and status](docs/PLAN.md), and every study's verdict in the [research log](docs/RESEARCH_LOG.md).

**Where to start:** to try a strategy, go to the [Quickstart](#quickstart). To choose one, see [Strategy families](#strategy-families). For the full how-to, see [docs/USAGE.md](docs/USAGE.md); for how the code works, [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). If you use a coding agent, point it at [AGENT_GUIDE.md](AGENT_GUIDE.md).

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

More details, including configuration, hyperopt, dry runs and live trading, are in [docs/USAGE.md](docs/USAGE.md).

_NOTES_:

- _**BinanceUS**_: I live in the USA, and most exchanges have blocked API access from here. All strategies should work, but you will need to find good parameters for your exchange.

- _**Mac M1**_: My development machine is a Mac M1 laptop. All scripts are written for _zsh_ (the default macOS shell). See [README_MACM1.md](README_MACM1.md) for package notes.

- _**MLX**_: Several strategies use neural network models implemented with Apple's MLX library (similar to PyTorch). Where possible, non-MLX alternatives are provided, but these are harder for me to test consistently. If you need a tensorflow version of a model, just let me know.

## Results and findings

### How good are the strategies?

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

I have done a lot of satistical studies on indicators, coins, timeframes, order books, filling problems etc. Those findings are summarised [here](us_spot_market_study.md). The quick summary is that it is unlikely that I can do any better through improved algorithms/models because there just isn't any more information to extract from the data. However, adding shorts does look promising in backtests. I can't run those in the USA, but there is now a strategy for people who can: see [LongShort Family](#longshort-family).

**Current plan and status:** [docs/PLAN.md](docs/PLAN.md) — what is being worked on now, the candidates waiting for fresh data, and how the project got here. Every study's verdict is in the [research log](docs/RESEARCH_LOG.md).

### Why consistent gains are so hard on a US exchange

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

### Which US venue?

Updated 24 December 2026. Binance.US used to be the default here because of its low fees. That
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

## Strategy families

All strategies share a common framework for entry/exit processing, custom exits, and stop-loss logic. There is also a consistent approach to normalization of data. The base framework lives in the _Framework_ directory.

Many of the strategies use Neural Networks (Machine Learning), which requires training the underlying models on lots of data. Even then, I had to implement Generative Adversarial Network (GAN) models to artificially enhance the data because there are simply not enough buy/sell signals to train the stategy models. Even then, many GAN variants do not result in realised improvements. Look in the GANs directory for more info.

| Family | What it does | More |
|---|---|---|
| _NNNC_ | Neural network that classifies each candle as sell, hold or buy, from technical indicators. The main line of work: the Kraken and Binance.US books are built on it. `NNNC_Kraken` is the best Kraken book in one strategy, ready to train and run; `NNNC_BinanceUS` is the Binance.US one | [README](NNNC/README.md), [details](docs/ARCHITECTURE.md#nnnc-family) |
| _LongShort_ | NNNC longs plus rule-based shorts in one wallet, for Binance global futures | [below](#longshort-family), [README](LongShort/README.md) |
| _NNMT_ | Multi-task neural network that predicts several things at once. Trails NNNC. `NNMT_Width` is ready to train and run | [README](NNMT/README.md), [details](docs/ARCHITECTURE.md#nnmt-family) |
| _NNPredict_ | Neural network that predicts the future gain itself instead of a class. Loses money on its own, except in backtests that trade only wide price swings (`NNPredict_Width`, before Binance.US's fee rise) | [README](NNPredict/README.md), [details](docs/ARCHITECTURE.md#nnpredict-family) |
| _Anomaly_ | Learns what "normal" looks like, then flags unusual points as buy or sell candidates | [README](Anomaly/README.md), [details](docs/ARCHITECTURE.md#anomaly-family) |
| _SimpleTrigger_ | Trigger rules without a model (e.g. the `gbb` Bollinger reversion trigger) on the shared entry framework. The baseline every model strategy must beat | [README](SimpleTrigger/README.txt) |
| _SimpleStrategies_ | One or a few indicators per file. Written as a baseline and to see how indicators behave. Do not trade these! | [README](SimpleStrategies/README.md) |
| _Basket_ | Slow strategies that hold and rebalance a basket of coins instead of trading signals | [README](Basket/README.md) |
| _Reversion_ | `OversoldReversion`, the rebound counterpart of the momentum basket | [README](Reversion/README.md) |
| _TSPredict_ | Time-series prediction with wavelets, FFTs and Kalman filters. **No forecasting approach works after costs** (feature 038, October 2026) | [README](TSPredict/README.md) |
| _Sklearn_ | RandomForest, XGBoost and similar classifiers on the neural-network pipeline | [README](Sklearn/README.md) |
| _NNWavelet_ | Neural networks on wavelet and FFT coefficients | |
| _Funding_ | Funding-rate carry strategy (`FundingCarry`) | |
| _StateFilters_ | Plotting strategies for the state-space and Koopman filter studies | |
| _Debug_ | Debug and plotting strategies (all begin with `Debug`) | [README](Debug/README.md) |
| _reference_ | Example strategies from other authors, for learning | [README](reference/README.md) |

### LongShort Family

`LongShort/` holds `NNNC_LongShort`, built on the NNNC reference book, and a variant that skips shorts in the most
volatile coins (`NNNC_LongShort_Calm`; about the same results so far). It trades **Binance global USDT
futures** without leverage, so it can't be used from the US.

- **Longs:** ten coins, with the NNNC entry rules, model and exits, using the best settings found so far.
- **Shorts:** thirty other coins, by a fixed rule without a model: short a coin that is near its 7-day low and still
  falling, then close it 8 % lower, 4 % higher, or after five days.
- **One wallet:** each coin belongs to one side only, and whichever trade comes first gets the money.

It learns its own thresholds when you train it, so you can download data, train and run it by following
[LongShort/README.md](LongShort/README.md). Expect less than the backtest figures above: on the long side alone, learned
thresholds made 20.7 % a year in the late half where my hand-set ones made 30.4 %. I could not test a dry run, because
Binance global blocks access from here. The design is in `specs/122-long-short-class/`.

## Repository reference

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
- _docs_ — the [usage guide](docs/USAGE.md), the [architecture guide](docs/ARCHITECTURE.md), and study write-ups (e.g. [docs/BINANCE_GLOBAL.md](docs/BINANCE_GLOBAL.md), [docs/MODEL_CHECK.md](docs/MODEL_CHECK.md), [docs/EXIT_AND_BACKTEST_MECHANICS.md](docs/EXIT_AND_BACKTEST_MECHANICS.md))
- _evaluation_ — the walk-forward fold harness every experiment runs on (`run_folds.py`, fold plans in `evaluation/folds/`); see [evaluation/README.md](evaluation/README.md)
- _hyperopts_ — custom hyperopt loss functions (copy to `user_data/hyperopts` to use)
- _regime_ — the market-phase / regime studies and their entry gate; see [regime/README.md](regime/README.md)
- _research_ — one package per study (screens, arms, judges, verdicts, pre-registrations), e.g. `research/model_check/` (the framework-independent model check)
- _scripts_ — shell scripts for backtesting, hyperopt, dry-run, and live trading
- _specs_ — spec-kit feature specifications, plans and task lists (`specs/NNN-name/`)
- _btc_corr_ — the BTC-behaviour study (does BTC price action predict altcoin returns?); see `btc_corr/FINAL_REPORT.md`

For the class hierarchy, model files, scalers and GANs, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Working with a coding agent

Note that, like the rest of the software world, I have been playing with agent-assisted coding, so some of the code might look a little strange. I added a file [AGENT_GUIDE.md](AGENT_GUIDE.md) that should be useful for agents (or humans) looking at the code.

If you use a coding agent (Codex, Claude Code etc) then ask it to read AGENT_GUIDE.md, which will point it to all of the research and testing that I have been doing with Binance US. All of the test code should be in the repo, so your agent should be able to rerun tests and studies if you want to try them on another exchange (or your own strategies). If you are a glutten for punishment, take a look at the research and specs directories, which contain documents for various features and studies.

### Reference repositories

Strategies I either used or learned from:

- https://github.com/freqtrade/freqtrade-strategies
- https://github.com/i1ya/freqtrade-strategies
- https://github.com/ntsd/freqtrade-configs
- https://github.com/froggleston/cryptofrog-strategies
- https://github.com/werkkrew/freqtrade-strategies
- https://github.com/brookmiles/freqtrade-stuff
- https://github.com/hansen1015/freqtrade_strategy/blob/main/heikin.py
- https://github.com/Foxel05/freqtrade-stuff
