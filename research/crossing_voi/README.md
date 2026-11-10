# 047 Crossing-event value-of-information screen

Spec: `specs/047-crossing-event-voi/`. Rule: `preregistration.json`, committed (89840f61) and amended
(2a7e5cfc) before any event row was scored. Report: `report.md`.

```bash
cd user_data/strategies; P="PYTHONPATH=.:evaluation ../../.venv/bin/python"
for m in events instrument stage1 stage0 stage2 verdict report; do $P -m research.crossing_voi.$m; done
```

Runtime is about 8 minutes in total (stage 0 155 s, stage 2 282 s). Recomputing from scratch gives identical
result files, apart from wall_seconds.

## Result 2026-11-10: NO_CANDIDATE

**The grammar:** 41 series × up/down × h ∈ {4, 16, 48, 96} = 332 rows, of which 162 are eligible.
- 148 were degenerate: near-certain or near-impossible within h;
- 2 alias pairs: APO ≡ PPO, and bb_position +1 ≡ z-score +2.

**Instrument:**
- MACD native agreement 1.0;
- ZLEMA truncation exact on 20,000 checks;
- the 045 table matches;
- the random control fails at every horizon;
- amended positive control (the trade's own fwd_ret(16) bit): raw +12.3 late / +18.9 E0, passes; stratified ≈ 0.

v1's middle-band control failed (`results/instrument_v1_failed.json`) because this book doesn't exit at the middle
band. It was replaced before any event row was scored.

**Predictable?** Yes, near term and mechanically. Present-state geometry gives balanced accuracy 0.85–0.95 at
h = 4–16 (stc75 down, aroon down, Fisher +0.9 down, PPO zero-cross down, guard −0.9 up), falling to ≈ 0.65–0.80
at h = 96.

**Worth knowing?**
- 51 of 162 rows pass on raw gain, but almost all of that is the trade's own return.
- Under decile stratification by the trade's own h-bar return, only `fwr_p09|up|48` survives: Fisher WR crossing up
  through +0.9 within 12 h, stratified +5.4 late / +5.2 E0 (chance expectation 0.0).
- Near misses: its down twin, `ema_x|up|48` and `rsi70|up|48`.

**Can a forecast keep it?** No.
- Break-even balanced accuracy is 0.67; the forecasters reach 0.55–0.59 (mechanical 0.57, I 0.59, N 0.55).
- The mechanical forecast split is negative (late −6.9, E0 −7.2): trades where the cross is predictable (Fisher WR
  already high at entry) are worse. The value lies in the unpredictable rally.

This is the 045 pattern again: the predictable part of a crossing is present state, with no P&L value beyond the
return, and the valuable part is a price-path forecast that nothing here reaches.
