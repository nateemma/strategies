# Tasks: 091 Kraken live path

- [x] T001 `research/live_path/producers.py`: crash_flags, bear_days, live_bars, freshness checks (pure)
- [x] T002 `research/live_path/test_live.py`: producers equal the research rules (crash.py flag_series,
  _crash_hold.bear_sets) on synthetic data with gaps; freshness rules. Note: the union of bar times is sorted
  explicitly (`sort=True`); pandas is changing its default, and `crash.py` relies on today's default too
- [x] T003 `research/live_path/btc_daily.py`: Kraken public daily OHLC for XBT/USD → `user_data/data/kraken_live/`
- [~] T004 `research/live_path/parity.py` (SC-001 PASS: 10,700 /USD bars, producer = rule on every bar; SC-002 PASS: 439 days, 100 %; SC-004 replay pending): SC-001 (/USD forward bars since 2026-09-01, producer vs research rule;
  /USD vs committed /USDT flags on the overlap), SC-002 (bear days), SC-004 (replay with producer-written files) →
  `out/parity.json`
- [x] T005 (bs_bear is logged, not stored on the trade: the stake is set before the trade exists) `NNNC/_live_inputs.py` + live branches in `_crash_hold.py`, `_bear_size.py`, `_mk_exit.py` (decisions
  stored on the trade; stale → safe default; status file); unit tests with a fake run mode
- [ ] T006 SC-003: re-run `plan_kn_he2s25mx_1m` seed 1 after the change and diff every trade against the committed
  results (only when no other heavy job runs)
- [x] T007 `config/config_kraken_dryrun_he2s25mx.json` (proposed, not applied) + config diff test
- [~] T008 (draft; finalise after T005) `research/live_path/RUNBOOK.md` (stop, config, class, cron line for btc_daily, start, checks, revert)
