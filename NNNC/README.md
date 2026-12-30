# NNNC — Neural Network N-ary Classification Strategies

Single-task classifiers that predict one of three classes per bar:
sell / hold / buy.  Inherits from `BaseNNStrategy`
(`Framework/BaseNNStrategy.py`).

Each strategy here pairs an architecture (LSTM, CNN, Transformer, …)
with an optional augmentation method (CTAB-GAN+, WGAN-GP).  The MLX
variants run natively on Apple Silicon.

## Main files

| File | What it does |
|---|---|
| `NNNCStrategy.py` | Family base class.  Wires `get_classifier_type` / `get_classifier` into the `BaseNNStrategy` pipeline; concrete strategies just override these to pick their architecture. |
| `NNNClassifier.py` | TF/Keras classifier factory.  Defines `ClassifierType` enum + `create_classifier()` returning per-architecture classifier instances (LSTM, CNN, GRU, Transformer, Wavenet, Attention, MLP, etc.). |
| `NNNClassifierMLX.py` | Apple-MLX classifier factory.  Mirrors the API of `NNNClassifier.py` but with MLX-native `nn.Module` implementations.  Drop-in via `create_classifier_mlx()`. |
| `NNNC_CGP.py` | Concrete strategy: base architecture (MLP) + CTAB-GAN+ augmentation. |
| `NNNC_CGP_LSTM2.py`, `NNNC_CGP_GRU.py`, `NNNC_CGP_CNN.py`, `NNNC_CGP_Transformer.py`, `NNNC_CGP_Attention.py`, `NNNC_CGP_TCN.py`, `NNNC_CGP_VAE.py`, `NNNC_CGP_Wavenet.py` | TF variants — same augmentation, different architecture. |
| `NNNC_CGP_MLX.py`, `NNNC_CGP_MLX_*.py` | Apple-MLX variants of the same architectures. |
| `NNNC_WGAN.py`, `NNNC_WGAN_MLX.py` | WGAN-GP augmentation instead of CTAB-GAN+. |

## Adding a new variant

1. Create `NNNC_<Name>.py` here.
2. Inherit from `NNNCStrategy` (or one of the `NNNC_CGP*` shims if the
   augmentation is the same).
3. Override `get_classifier_type()` to return your `ClassifierType` (or
   `ClassifierTypeMLX`) value.
4. Run a long-timerange backtest to train and save the model.

See `docs/USAGE.md` for build/test commands.

## NNNC_Kraken: the best Kraken book, ready to train and run

`NNNC_Kraken` puts the best settings of our Kraken studies in one strategy. It trades ten coins on Kraken spot, on 15-minute candles, and only
buys (no shorts):

- It buys deep dips on wide price swings. A small neural network, volatility and Bitcoin's 200-day average set the size of each trade.
- Buys and planned sells are first offered as resting (maker) orders for 15 minutes, then filled at the market. Stops always sell at the market.
- Trades opened during a market-wide fall keep a wide stop.

> **Results are provisional.** Every setting was chosen on past years that had already been studied, and the authors have not traded it with
> real money. Start with a dry run, and do not trade money you cannot lose.

Backtests with 1-minute detail, a fixed 10,000 wallet, Kraken's fees and an assumed spread, mean of two training seeds. "Learned" is what you get
from the steps below; "hand-set" is the research version, whose three numbers we fixed by hand for each test period:

| | 2023-24, a year | 2025 to September 2026, a year | 2022 | Largest fall in 2022 |
|---|---|---|---|---|
| Learned | +24.6 % | +8.6 % | −10.4 % | 14.0 % |
| Hand-set | +25.1 % | +11.2 % | −11.4 % | 12.2 % |
| Cash (3-month US T-bills) | 5.0 % | 3.9 % | | |

- The recent half leans on October 2025: without that month the learned version makes 6.0 % a year.
- Real costs of market orders on Kraken were higher than assumed here (study 102). They took about 0.8 points a year off the recent half of the
  hand-set version.
- From 7 September to 6 December 2026 it made about nothing (−0.2 %).

You need a Kraken account for real trading (a dry run works without one) and an Apple Silicon Mac (the model uses MLX). Run everything from the
freqtrade folder, with this repository in `user_data/strategies`, and once per terminal:

```
export PYTHONPATH=user_data/strategies
```

### 1. Get the candles

Kraken's API only gives the last 720 candles, so history has to be built from trades. Download Kraken's
[trading history files](https://support.kraken.com/hc/en-us/articles/360047543791-Downloadable-historical-market-data-time-and-sales-) and unzip them into
`user_data/data/kraken/trades_csv` (see freqtrade's [Kraken notes](https://www.freqtrade.io/en/stable/exchanges/#historic-kraken-data)). Then:

```
freqtrade convert-trade-data --exchange kraken --format-from kraken_csv --format-to feather
freqtrade download-data -c user_data/strategies/config/config_kraken_book.json -p ".*/USD" --dl-trades --timeframes 1m 15m 1d --timerange 20210101-
```

The second command adds the trades since the last file and makes the candles. Bitcoin (`BTC/USD`) is needed for its 200-day average, although it is
not traded; `-p` must include it. To name the pairs instead: `-p BTC/USD ZEC/USD XRP/USD SOL/USD LINK/USD NEAR/USD AAVE/USD AVAX/USD LTC/USD BCH/USD DOT/USD`.

We have not run these two commands end to end ourselves: our own candles were built from the same trade files with other scripts. The steps after
this one were run in a clean copy.

### 2. Make the scalers (once)

```
freqtrade backtesting -c user_data/strategies/config/config_kraken_book.json --strategy-path user_data/strategies/Framework --strategy CreateScalers --timerange 20210101-20260101
```

It writes `saved_data/main_scaler.pkl`. If you already have one from other strategies here, keep it and skip this step, because replacing it
invalidates every model trained with it.

### 3. Train

A backtest without a model trains one. Give it several years, and leave out the period you want to test on:

```
freqtrade backtesting -c user_data/strategies/config/config_kraken_book.json --strategy-path user_data/strategies/NNNC --strategy NNNC_Kraken --timerange 20210101-20260101
```

The model and `calibration.json` (three numbers the strategy learns from the same candles) are saved together under `saved_data/mainline/`. The
profit printed by this run means nothing: it is measured on the candles the model learned from. A model without its `calibration.json`
is refused.

### 4. Test on later candles

```
freqtrade backtesting -c user_data/strategies/config/config_kraken_book.json --strategy-path user_data/strategies/NNNC --strategy NNNC_Kraken --timerange 20260101- --timeframe-detail 1m
```

### 5. Dry run

```
freqtrade trade --dry-run -c user_data/strategies/config/config_kraken_book.json --strategy-path user_data/strategies/NNNC --strategy NNNC_Kraken --db-url sqlite:///tradesv3.kraken_book.sqlite
```

A dry or live run never trains. If Bitcoin's or the coins' candles are missing or old, it uses the careful choice (small stakes, normal stops) and says
so in the log.

### Settings (class attributes; change them in a subclass)

| Name | Default | Meaning |
|---|---|---|
| `LONG_STAKE` | 900 | size of a trade for a 10,000 wallet; scale it with yours |
| `VOL_TILT` | on | larger stakes when the coin is more volatile than usual |
| `BEAR_SCALE` | 0.25 | stakes while Bitcoin is below its 200-day average |
| `CRASH_HOLD` | on | a trade opened during a market-wide fall keeps its wide stop |
| `MK_ENTRY` | on | buys are first offered as resting orders |
| `MX_ON` | on | planned sells are first offered as resting orders |

Design and test rules: `specs/124-kraken-book-live/`. Tests: `NNNC/tests/test_kraken.py`.
