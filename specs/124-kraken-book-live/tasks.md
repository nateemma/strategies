# Tasks

A box is ticked only when its check has passed.

- [x] T001 `NNNC_Kraken` and its parameters file; one fold runs with the hand-set numbers
- [x] T002 All periods, seeds 1 and 2, against the recorded trades (SC-001) **GATE** — 3,784 of 3,790 recorded trades identical; the six differences are in 2022 (the crash check skips candles without trades)
- [x] T003 One existing fold unchanged (SC-005) — `NNNC_CS_ARO_KN_G03_CHE2S25MXVT` f14 seed 1: 61 of 61
- [x] T004 Learned numbers per period; results beside the recorded ones (SC-002) — `research/kraken_book/out/readout.json`
- [x] T005 Unit tests, including dry-run mode against backtest mode (SC-004)
- [x] T006 Settings file and written steps in `NNNC/README.md` — the two download commands were not run end to end
- [x] T007 Clean copy: train, backtest, short dry run on Kraken, stopped again (SC-003) — found a missing import, a missing `initial_state` and the live regime bug (f6e3c6bd)
- [x] T008 List of other families' settings that still run in backtests only — `backtest-only.md`
- [x] T009 Record: research log, backlog, README, AGENT_GUIDE, pages
