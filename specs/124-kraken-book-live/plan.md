# Plan: The best Kraken book as one strategy

**Decision 1: reuse, don't copy.** `LongShort/_long_book.py`, `_calibration.py` and `_history.py` already do FR-002 and FR-003 in every
mode. They are frozen by hash for study 123, so they are imported as they are. The new class only names Bitcoin's pair on Kraken
(`BTC/USD`) and adds maker exits (`NNNC/_mk_exit.py`, whose live path runs in the current dry-run bot).

**Decision 2: one class.** `NNNC/NNNC_Kraken.py`:
`NNNC_Kraken(LongBookMixin, CalibrationMixin, MakerExitMixin, MakerMixin, NNNC_CS_ARO_KN_G03)`. No research logs.
The mixin order must keep the recorded order of stake rules: volatility, liquidity cap, bear, wallet limit.

**Decision 3: model key.** The new attributes are sizing and execution only, so the key equals g03's and the recorded fold
models load. Checked by the runs (`FT_MODEL_EVAL_STRICT`).

**Decision 4: Bitcoin's daily candles.** A backtest reads stored `1d` candles; the test folder gets them resampled from the 15-minute
Kraken candles the research used. A dry or live run asks Kraken (720 daily candles are enough for a 200-day average).

**Decision 5: settings file.** `config/config_kraken_book.json`: spot, USD, the ten coins, limit exits, 20-minute timeouts, dry run on, no keys,
no API server.

**Tests**: `research/kraken_book/` runs the class on recorded periods with hand-set numbers (SC-001), learns the numbers with the
recorded models, and runs again (SC-002). The readout is 104's, so costs and periods are the same.
