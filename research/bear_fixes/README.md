# 052 bear fixes on the w_free width book (051 loss-anatomy follow-up)

Pre-registration: `preregistration.json` (a85efd4c, committed before any run). The user lifted the NNNC suspension
for A and B only (2026-11-10). Mixins: `NNNC/_bear_exits.py` (default off). Verdict: `verdict.json`.

**Instrument OK:**
- the neutral arms are byte-identical to w_free (f00, f08) and to w_free_y22 (f00);
- the lock filled 1078 times;
- the cap removed entries on 12 folds.

| fix | early pp | late pp | paired | E0 (2022) pp | B25 net (USDT) | verdict |
|---|---|---|---|---|---|---|
| A profit lock (+1% closed high → stop at entry +0.25%) | −14.15 | −8.63 | WORSENED (−22.8) | **+5.18** (−14.90 → −9.72) | 104 vs 472 | FAIL |
| B cascade cap (no entry while ≥ 3 open trades ≤ −3%) | −4.94 | −6.28 | WORSENED (−11.2) | −1.09 | −18 vs 472 | FAIL |

**Reading:**
- **A does what the anatomy predicted in 2022** (+5.2 pp), but costs more in every other period:
  - take-profit exits fall from 583 to 406, and stop exits rise from 161 to 908;
  - most winners dip back to entry after reaching +1%, before they hit the ATR take-profit;
  - freed slots re-enter (E0: 901 trades vs 602).
- **B hurts everywhere, 2022 included.** The entries it refuses during cascades were profitable on average, so buying
  dips during a cascade pays. This is consistent with Nagel's (2012) finding that liquidity provision earns more in
  stress.

Run: `zsh -ic '... -m research.bear_fixes.run'`, then `... -m research.bear_fixes.judge` (from `user_data/strategies`,
`PYTHONPATH=.:evaluation`).

## Follow-up: lower lock levels (offline screen, 2026-11-10)

`lock_screen.py` replays each w_free trade's own candles with the +1% trigger and a lower lock: break-even, −0.5,
−1, −1.5, −2%, or −1 / −1.5 / −2 × atr_pct_roll. It does not model knock-on effects (freed slots, re-entries).
- **Calibration:** at +0.25% (arm A), the replay agrees with the arm's lock / no-lock call on 99.5% of the 1493
  shared trades. The detector was amended after the first run, which read 0.8995: gapped fills below the lock
  price were being missed.
- **Rule** (fixed before running): replay Δ > 0 in E0 and ≥ 0 in early AND late. **No level passes.**

| level | E0 Δpp | early Δpp | late Δpp | TP winners clipped (E0/early/late) |
|---|---|---|---|---|
| +0.25% (A) | +9.4 | −23.0 | −12.0 | 163 / 165 / 147 |
| −1% | +7.4 | −24.8 | −12.9 | 98 / 106 / 90 |
| −2% | +9.4 | −22.1 | −11.5 | 62 / 65 / 55 |
| −2×ATR | +6.0 | −21.7 | −11.3 | 61 / 64 / 53 |

**Why lowering the lock doesn't help:**
- It halves the number of winners clipped, but each clipped winner now gives up more, so the cost per era barely
  moves.
- The losers it caps (about 71 in E0) fall far below every level, so the 2022 gain stays at about +6 to +9 pp.
- Winners that touch +1% and then fall 2% or more before take-profit are as common in 2023–26 as in 2022. Dip
  depth after the trigger doesn't separate the two.
- The replay costs more than the arm did (arm A was −14 / −9 pp), because the arm recovered some of it through
  re-entries.
