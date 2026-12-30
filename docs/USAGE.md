# Usage guide

How to configure, download data, backtest, optimise and run the strategies. For the shortest path, see the [Quickstart](../README.md#quickstart) in the main README.

Commands are run from the freqtrade folder unless stated.

**Contents:** [Setting Up Your Configuration](#setting-up-your-configuration) · [Downloading Test Data](#downloading-test-data) · [Generating a Pairlist](#generating-a-pairlist) · [Backtesting](#backtesting) · [Plotting Results](#plotting-results) · [Hyper-Parameter Optimisation](#hyper-parameter-optimisation) · [Hyperopt Loss Functions](#hyperopt-loss-functions) · [Scripts Reference](#scripts-reference) · [Dry Runs](#dry-runs) · [Live Trading](#live-trading)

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
`NNNC_LongShort` with `config/config_longshort.json` (see [LongShort Family](../README.md#longshort-family)), which I can only backtest.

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
