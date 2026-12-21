# Live path for the 090 exit-decision models (TPD, TMD)

Status 2026-12-21: backtest only. `NNNC/_exit_dec.py` acts only when the run mode is backtest and reads its inputs
from research files. This note lists what a dry-run or live bot needs; the work joins spec 091 (backlog B18), which
builds the same kind of live inputs for HE2 / S25 / MX.

## What the decision needs at the decision minute

| Input | Backtest source today | Live source |
|---|---|---|
| Pair 1-minute bars up to the decision bar (returns 1/5/15/60/240 min, ranges 15/60) | `<datadir>/<PAIR>-1m.feather` | the bot's own 1-minute candles (an informative pair/timeframe), ≥ 240 minutes of history — inside the startup window |
| BTC 15-minute bars closed by then (returns 15/60/240 min) | `BTC_USDT-15m.feather` | the bot's BTC/USD 15-minute candles |
| Trade state (net now, age, peak, drawdown from peak, reason, is_1d) | the backtest trade | the live trade object (same fields) |
| Crash flag at the signal bar | `research/kraken_crash/flags_A1.json` | 091 producer `crash_flags` (stored on the trade at the fill) |
| BTC 200-day regime | BTC feather | 091 producer `bear_days` on the daily BTC/USD file |
| Frozen model | `research/exit_dec/models/arm/<POINT>_<fold>.json` | the f16 model files (hashes in amendment 11), or a model refitted on a fixed schedule |

## Points to settle before a dry-run

1. **/USD vs /USDT.** The models were fitted on facts from /USDT research bars; the bot trades /USD. Check on the
   recorded Kraken forward bars that the facts agree closely (the 091 parity approach), before trusting live choices.
2. **Store the choice on the trade.** The decision is made once, at the first firing; keep it in the trade's custom
   data so a restart cannot change it (as 091 does for HE2).
3. **Parity (spec 090 T012):** re-compute every recorded pre-f16 decision with the live feature code from recorded
   bars and require ≥ 99 % agreement with the backtest's choice.
4. **Order handling:** a TP hold sets take-profit off for the trade; a TIME hold suppresses the unclog exits. Both are
   exit-signal changes only; no new order types.

Nothing here changes the running dry-run bot. Starting any bot stays the owner's decision.
