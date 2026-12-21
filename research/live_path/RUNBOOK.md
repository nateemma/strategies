# Runbook: a dry-run bot for the HE2+S25+MX book (spec 091)

Commands only. Starting, stopping or switching a bot is the owner's decision (backlog Q1). Nothing here touches the
running g03 dry-run (port 8082), the binance.us bots or the depth recorders.

## Before starting (all must hold)

1. 091 tasks T005 (live branches) and T006 (backtests unchanged, SC-003) are done and committed.
2. Tests and parity pass:
   ```sh
   cd user_data/strategies
   PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m pytest -q research/live_path/test_live.py
   PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.live_path.parity   # SC-001 / SC-002 pass
   ```
3. Fresh BTC daily file (also the daily job, step A):
   ```sh
   PYTHONPATH=. ../../.venv/bin/python -m research.live_path.btc_daily
   ```

## A. Daily BTC/USD refresh (cron line to add with `crontab -e`)

```
15 0 * * * cd <freqtrade root>/user_data/strategies && PYTHONPATH=. ../../.venv/bin/python -m research.live_path.btc_daily >> ../logs/btc_daily.log 2>&1
```
00:15 local is after the UTC day closes in every US time zone in winter and summer. If the job stops, the bot
treats the regime as stale after 2 days and uses quarter stakes (safe default), and says so in its log.

## B. Start the HE2+S25+MX dry-run BESIDE g03 (recommended)

Own config (port 8083, limit exits, 20-minute timeouts), database, log and pid file:
```sh
zsh user_data/strategies/scripts/kraken_dryrun_he2s25mx.sh start
zsh user_data/strategies/scripts/kraken_dryrun_he2s25mx.sh status
```
g03 keeps running on 8082, so its record continues and the two can be compared trade by trade.

## C. Checks after start

- First hour: `grep -E "live input|stale|crash flag|bear" user_data/logs/kraken_dryrun_he2s25mx.log | tail`
  — both inputs reported fresh; no stale warnings.
- `cat user_data/data/kraken_live/status.json` — per input: last update, fresh, default applied (written by T005).
- After the first entry: the trade's custom data holds `ch_hold` and `bs_bear`; after the first custom exit a post
  one tick above the close, then a fill or, after 15 minutes, a re-price to the bid.
- Weekly: compare with a backtest of the same days (as `research/kraken_dryrun/compare.py` does for g03).

## D. Stop / revert

```sh
zsh user_data/strategies/scripts/kraken_dryrun_he2s25mx.sh stop      # stops only this bot (pid file + config check)
```
Nothing else changes; g03 was never stopped. Remove the cron line from step A if the bot is retired.

## E. Replace g03 instead (only if the owner prefers one bot)

```sh
zsh user_data/strategies/scripts/kraken_dryrun.sh stop                # g03
zsh user_data/strategies/scripts/kraken_dryrun_he2s25mx.sh start
```
Revert: stop the new one, `kraken_dryrun.sh start` again (g03's database is untouched).
