# LongShort: one strategy that buys some coins and shorts others

`NNNC_LongShort` trades Binance global USDT futures, without leverage, on 15-minute candles:

- **Long side**: ten coins. It buys deep dips (the NNNC width book). A small neural network, volatility and Bitcoin's phase set the size.
- **Short side**: thirty other coins. A fixed rule without a model: every four hours, short a coin that is near its 7-day low and fell over
  the last 24 hours. Close it 8 % lower, 4 % higher, or after five days.

A coin belongs to one side only. Both sides share one wallet; whoever comes first gets the money.

> **Results are provisional.** Every setting was chosen on past years that had already been studied, and the authors have not traded it.
> The short side's weak points: its gain in 2025-26 rests on a few days of sharp falls, it earned little in the 2020-21 rise, and it loses
> when stops fill much worse than assumed. Start with a dry run, and do not trade money you cannot lose.

Backtests after costs, on a 10,000 wallet, mean of the four check hours (study 122):

| | 2022 | 2023-24, per year | Dec 2024 to Sep 2026, per year |
|---|---|---|---|
| Both sides, the version that was judged (without volatility sizing) | +46.5 % | +57.0 % | +19.5 % |
| Both sides, default settings with our own hand-chosen numbers | +52.2 % | +71.2 % | +40.0 % |

About two thirds of the judged version's last column comes from one month, October 2025; without it that column is +6.8 %.
Your own training run learns its own numbers. In our test of the long side alone, learned numbers made 20.7 % a year in
the last column where ours made 30.4 %, so expect less than the second row.

**Variant: `NNNC_LongShort_Calm`.** The same strategy, but it opens no new short on a coin whose 7-day volatility is in the top fifth
of all short coins' values over the past year. Shorts in such coins hit their stop more often. In the backtest of the judged version it made +42.4 % in
2022 and 57.9 % / 19.9 % a year after that (study 129): slightly more than the table's first row in the later years, and 4 points less
in 2022. With the default settings it was slightly worse in the last column (39.3 %). The difference is too small to call it better;
`NNNC_LongShort` stays the main version. It also needs the daily candles of the short coins, which step 2 downloads.

You need a Binance global account that may trade futures (not Binance.US) and an Apple Silicon Mac (the model uses MLX). Run everything from the
freqtrade folder, with this repository in `user_data/strategies`, and once per terminal:

```
export PYTHONPATH=user_data/strategies
```

## 1. Choose the coins

The settings file `config/config_longshort.json` holds both lists. To rebuild the short list for the current month:

```
python user_data/strategies/scripts/longshort_short_list.py --write
```

It takes the thirty most traded futures coins that qualify. Keep a list fixed while you test or run: do not change it because of how a coin did.

## 2. Download the candles

```
freqtrade download-data -c user_data/strategies/config/config_longshort.json --timeframes 15m 1d --timerange 20200101- --prepend
freqtrade download-data -c user_data/strategies/config/config_longshort.json --timeframes 1m --timerange 20250101- --prepend
```

The daily candles are for Bitcoin's 200-day average (`BTC/USDT:USDT` must be among the downloaded pairs; it normally is on the short
list). The 1-minute candles make the backtest's order fills more realistic; the shorts do not need them.

## 3. Make the scalers (once)

```
freqtrade backtesting -c user_data/strategies/config/config_longshort.json --strategy-path user_data/strategies/Framework --strategy CreateScalers --timerange 20210101-20260101 -p ZEC/USDT:USDT XRP/USDT:USDT SOL/USDT:USDT LINK/USDT:USDT NEAR/USDT:USDT AAVE/USDT:USDT AVAX/USDT:USDT LTC/USDT:USDT BCH/USDT:USDT DOT/USDT:USDT
```

Only the ten long coins (`-p`): the short side uses no model. It writes `saved_data/main_scaler.pkl`; if you already have one from other
strategies here, keep it and skip this step, because replacing it invalidates every model trained with it.

## 4. Train

A backtest without a model trains one. Give it several years, and leave out the period you want to test on:

```
freqtrade backtesting -c user_data/strategies/config/config_longshort.json --strategy-path user_data/strategies/LongShort --strategy NNNC_LongShort --timerange 20210101-20260101
```

The model and `calibration.json` (three numbers the long side learns from the same candles) are saved together under `saved_data/mainline/`. The
profit printed by this run means nothing: it is measured on the candles the model learned from. A model without its
`calibration.json` is refused.

## 5. Test on later candles

```
freqtrade backtesting -c user_data/strategies/config/config_longshort.json --strategy-path user_data/strategies/LongShort --strategy NNNC_LongShort --timerange 20260101- --timeframe-detail 1m --fee 0.0005
```

## 6. Dry run

```
freqtrade trade --dry-run -c user_data/strategies/config/config_longshort.json --strategy-path user_data/strategies/LongShort --strategy NNNC_LongShort
```

It refuses to start without a trained model, on another market, or when a coin is on both lists or on none. A dry or live run never trains.

## Settings (class attributes; change them in a subclass)

| Name | Default | Meaning |
|---|---|---|
| `LONGS_ON`, `SHORTS_ON` | on | switch a side off |
| `LONG_STAKE`, `SHORT_STAKE` | 900, 300 | size of a trade for a 10,000 wallet; scale both with yours |
| `SHORT_CLOCK` | 0 | hour (0 to 3, UTC) of the first four-hourly check. Results are judged on the mean of all four |
| `SELL_LONG_ON_SHORT_SIGNAL` | off | sell an open long when its own coin gives a short signal |
| `CRASH_HOLD` | on | a long opened during a market-wide fall keeps its wide stop |
| `BEAR_SCALE` | 0.25 | long stakes while Bitcoin is below its 200-day average |
| `VOL_TILT` | on | larger long stakes when the coin is more volatile than usual |
| `MK_ENTRY` | on | longs are first offered as resting orders |

Design and test rules: `specs/122-long-short-class/`. Tests: `LongShort/tests/`.
