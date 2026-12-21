# Implementation Plan: Kraken live path for the crash hold, bear stake and maker exits

**Spec**: `specs/091-kraken-live-path/spec.md` · **Backlog**: B18 · **Date**: 2026-12-21

## Summary

Make HE2 (crash hold), S25 (bear quarter stake) and MX (maker exits) act in dry-run and live, from inputs a running
bot can keep fresh, without changing a single backtest decision. Backtests keep reading today's research files;
dry-run and live read two small live producers (pure functions with a staleness check) and store each per-trade
decision on the trade, so a restart cannot change it. Nothing is applied to the running bot: the output is code, a
proposed config, parity evidence and a runbook.

## Technical context

- Python 3.12 in the freqtrade venv; freqtrade strategy callbacks (`custom_stoploss`, `custom_stake_amount`,
  `custom_exit_price`, `adjust_order_price`, `order_filled`, `bot_loop_start`); trade custom data
  (`trade.set_custom_data` / `get_custom_data`) for decisions that must survive a restart.
- Data: the bot's own 15-minute candles of the 10 traded /USD pairs (startup ~720 bars); Kraken public daily OHLC
  (up to 720 days) for BTC/USD; recorded Kraken forward bars `user_data/data/external/kraken/fwd15/*USD_15.feather`
  (2026-09-01 onward) for parity.
- CPU only. No training. The byte-identity check re-runs committed folds (about 10 minutes per seed at 1-minute detail).

## Constitution / project rules check

- Running bots and recorders untouched (FR-010): PASS by design — dry-run tests use their own port and database;
  the runbook is commands for the owner.
- Backtests unchanged (FR-004): enforced by SC-003, run before anything else is accepted.
- Framework stays strategy-agnostic: all code goes in `NNNC/` mixins and `research/live_path/`; nothing in `Framework/`.
- No pair-specific code: the traded-pair list is the book's existing `TRADED` tuple, not per-pair branches.
- Public data download (Kraken OHLC): standing OK.

## Decisions (research)

- **R1 Mode split.** Each mixin asks one helper, `_live_inputs()` = runmode in (dry_run, live). Backtest path: the
  existing code, byte for byte (same files, same caches). Live path: the producers below. No env variable or class
  attribute changes the backtest path. *Alternative rejected*: making backtests also use the producers — that would
  change past inputs (USD vs USDT, bar gaps) and void the recorded verdicts.
- **R2 Crash flag, live.** In `bot_loop_start`, for each of the 10 /USD pairs take the analysed 15-minute frame,
  drop bars with zero volume (trade-built research bars have no row for an empty interval; the live endpoint returns
  a zero-volume bar, see LIVE_READINESS item 1), take the 16-row return on each pair's own series, count pairs ≤ −5 %,
  flag when ≥ 5, then hold the flag for 8 bars (the bar and the 7 before). Same arithmetic as
  `research/kraken_crash/crash.py flag_series`, moved into a pure function both can call
  (`research/live_path/producers.py: crash_flags(closes_by_pair)`); `crash.py` is not changed (its output files stay
  as committed). Fresh = at least 8 of 10 pairs have a bar within the last 30 minutes.
- **R3 Decision stored on the trade.** HE2 decides once, at the fill (`after_fill`), from the flag at the signal bar
  (entry candle − 15 min), and stores `ch_hold` (true/false) plus the inputs in the trade's custom data. Later calls
  read it back. Needed because a trade can live 10 days while the bot's history is 7.5 days. Stale flags at the fill
  → `ch_hold = false` (the book's normal −5 % cut), logged as a staleness decision.
- **R4 BTC regime, live.** A daily job (`research/live_path/btc_daily.py`) fetches Kraken public daily OHLC for
  XBT/USD, keeps completed days only, writes `user_data/data/kraken_live/BTC_USD-1d.feather` and a stamp. The producer
  `bear_days(daily_closes)` = previous daily close below the 200-day average of daily closes up to that day (same
  rule as `_crash_hold.bear_sets` sma200). Fresh = the last completed day is yesterday or the day before, and ≥ 201
  closes. Stale → bear (quarter stake). The cron entry is a runbook step for the owner, not installed by this feature.
- **R5 Maker exit, live.** freqtrade's time-in-force is per side, so post-only would also apply to the fallback. Use
  a plain limit (GTC) one tick above the decision close: it rests as a maker order unless the price has already moved
  above it, in which case it fills at a better price than the post. After 15 minutes `adjust_order_price` re-prices
  to the proposed (bid-side) rate, a marketable limit = the taker fallback, as in the backtest. Post bookkeeping keyed
  by the order id instead of the in-memory dict, so it survives a restart. Record how often a post fills at once
  (crossed) so a later check can compare with the backtest.
- **R6 Proposed config.** `config/config_kraken_dryrun_he2s25mx.json` = the running dry-run config with
  `order_types.exit = "limit"` (stops and emergency exits stay market), `unfilledtimeout.entry` and `.exit` = 20
  minutes (longer than one bar and than the 15-minute rest), its own port and database name. A test checks every other
  key equals the running config.
- **R7 Parity.** (a) Producers vs research rule: run `crash_flags` and `crash.py`'s rule on the same /USD forward
  bars since 2026-09-01 → must agree on 100 % of bars (SC-001); also report /USD vs the committed /USDT flags on their
  overlap (Sept 2026), differences listed. (b) Bear days from the BTC/USD daily file vs the research BTC/USDT regime
  on every common day (SC-002). (c) Replay: backtest the book from 2026-12-07 with `FT_CRASH_FLAGS` / `FT_BEAR_BTC`
  pointing at files written by the producers vs at files written by the research builders on the same bars
  (SC-004). (d) Switch logic: unit tests with a fake runmode (backtest path untouched, live path reads custom data,
  stale defaults).
- **R8 Byte identity (SC-003).** Re-run `plan_kn_he2s25mx_1m` seed 1 and compare every trade with the committed
  results file. Runs only after the 090 arm runner has finished (one heavy job at a time).

## Structure

```
NNNC/_live_inputs.py            mode helper, producer calls, freshness status file, trade custom-data helpers
NNNC/_crash_hold.py             live branch at the fill (R3); backtest branch unchanged
NNNC/_bear_size.py              live branch (R4); backtest branch unchanged
NNNC/_mk_exit.py                live branch (R5); backtest branch unchanged
research/live_path/producers.py crash_flags(), bear_days(), freshness checks (pure)
research/live_path/btc_daily.py daily BTC/USD fetch (public endpoint)
research/live_path/parity.py    R7 a–c, writes out/parity.json
research/live_path/test_live.py R7 d + config diff test
research/live_path/RUNBOOK.md   switch, checks, revert (commands only)
config/config_kraken_dryrun_he2s25mx.json   proposed, not applied
```

Data model: crash flag (bar time, flagged, pairs fresh), bear day (date, previous close, 200-day average, bear),
status file `user_data/data/kraken_live/status.json` (per input: last update, fresh, default applied), trade custom
data `ch_hold`, `bs_bear`, `mx_post` (price, order id, time).

## Quickstart (validation)

1. `pytest research/live_path/test_live.py` — switch logic, stale defaults, config diff.
2. `python -m research.live_path.btc_daily` — writes the BTC/USD daily file (public download).
3. `python -m research.live_path.parity` — SC-001, SC-002, SC-004 → `research/live_path/out/parity.json`.
4. After the 090 runner: re-run `plan_kn_he2s25mx_1m` seed 1 and diff against the committed results (SC-003).
5. Optional: a dry-run on a spare port with the proposed config for one day to see posts, fallbacks and the status
   file (separate database; the running bot untouched).
