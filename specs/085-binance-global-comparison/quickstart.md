# Quickstart: Binance Global Venue Comparison (085)

**Prerequisites**:
- the freqtrade venv;
- `~/.freqtrade_env`;
- the books' existing models in `saved_data/models` (the keys check confirms them);
- network access to `data.binance.vision` (downloads OK'd 2026-12-18);
- about 2 GB of free disk;
- no other research job running.

## Full run (one command)
```zsh
cd user_data/strategies
nohup zsh research/venue_global/run_global.sh >> research/venue_global/out/run_global.log 2>&1 &
```
Expected:
- the log shows `data accepted`, `model keys differing: none`, 24 `DONE` lines, `instrument PASS`, results, and `report written`;
- the chain commits `research/venue_global/out/*`, the plans and results, `docs/BINANCE_GLOBAL.md` and the README link.

Run time is about 3 hours, plus the first download.

## Validation scenarios
1. **Data verification refuses bad input.** Corrupt one byte of a downloaded zip and run `data fetch`. Expect exit 1 naming that file, with nothing converted. Restore the file by deleting it and fetching again.
2. **Timestamps.** After `data convert`, the last 15m bar of each pair is at or after the data end date, and no bar is dated after today.
3. **Rebuild.** `out/data.json` shows `rebuild_15m_match ≥ 0.99` and `accepted: true` for all 12 symbols.
4. **Keys.** `books keys` prints `none`. A plan whose model key differed from its source would mean retraining by accident.
5. **Instrument.** `readout check` gives PASS. Then `readout results` succeeds, and on a FAIL it refuses.
6. **Report.** `docs/BINANCE_GLOBAL.md` renders on GitHub (push, then open). It shows the caveats, data end, run date and all tables, and the README links to it.
7. **Determinism.** Re-running `readout results` and `report` on unchanged data gives an identical `results.json`. The report changes only in its run date.
8. **Privacy.** `grep -nE "/Users/|@" docs/BINANCE_GLOBAL.md research/venue_global/out/*.json` finds nothing personal.
