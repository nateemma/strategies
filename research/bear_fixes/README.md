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
