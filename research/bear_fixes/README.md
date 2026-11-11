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

## Follow-up: trigger-moment separation (pre-registered 50ee6dbb)

`trigger_screen.py` covers the 1357 trades that reached +1% (losers: 73 / 52 / 50). It tests six variables known at
the close of the trigger candle.
- **S1:** only **trig_close_ret** survives (how far the trigger candle's close sits above entry; a lower close
  means a loser). AUC is 0.336 / 0.325 / 0.360, beyond the shuffle p05 (about 0.43) in every era. The other five
  fail: bars to trigger, BTC since entry, BTC 16-bar return, other trades underwater, and ATR.
- **S2:** a lock applied only when trig_close_ret is below its pooled median **fails** the screen rule.

| lock level | E0 Δpp | early Δpp | late Δpp |
|---|---|---|---|
| +0.25% | +10.7 | −11.1 | −11.8 |
| −1% | +7.5 | −12.4 | −11.2 |

- **Why it fails anyway:** losers are only about 11% of the trades that reach +1%. Even with an AUC of 0.66, the
  weak-close half is still mostly winners that the lock clips.
- **What did improve:** against the unconditional lock, the early cost halves (−23 → −11) while the E0 gain holds.

## Follow-up: exit at the next open after a weak trigger close (pre-registered 983c75a6)

Both cuts **fail** the screen rule.

| cut | exits (E0/early/late) | E0 Δpp | early Δpp | late Δpp | B25 ΔUSDT |
|---|---|---|---|---|---|
| close < median (+1.18%) | 239 / 215 / 203 | +11.0 | −12.1 | −11.7 | −724 |
| close ≤ +0.25% | 48 / 52 / 52 | +6.7 | −5.7 | −4.9 | −314 |

- **The cut hits losers about equally often in every era.** At ≤ +0.25% it catches 14 losers in E0, 12 in early
  and 8 in late.
- **But only E0's losers are big.** Cutting them is worth +17.4 pp in E0, against +2.4 pp in early and +1.1 pp in
  late.
- **Meanwhile the TP winners it cuts cost about the same in every era.**
- **Conclusion:** after the +1% trigger, what separates 2022 is how big the losses get, not how often trades
  lose. Nothing known at the trigger predicts that size.

## Follow-up: hard loss cap inside the 24 h grace window (pre-registered 1bfd254d)

All five caps **fail** the screen rule.

| cap | E0 Δpp | early Δpp | late Δpp | winners cut (E0/early/late) |
|---|---|---|---|---|
| −5% | +0.0 | −33.3 | −7.0 | 90 / 93 / 69 |
| −8% | +4.2 | −25.6 | −10.5 | 31 / 44 / 38 |
| −12% | +6.5 | −12.5 | −7.4 | 9 / 16 / 16 |
| −3×ATR | +13.1 | −34.2 | −10.0 | 168 / 172 / 149 |
| −5×ATR | +7.4 | −35.0 | −8.1 | 101 / 113 / 93 |

- **Deep dips recover more often after 2022.** In early, 16 trades fell below −12% within 24 h and still finished
  as winners. The early era is where the book's dip-recovery edge pays most, and every cap cuts into it.
- **Losses below −5% are not unique to 2022:**
  - E0: 93 such trades, −75 pp;
  - early: 37 trades, −15 pp;
  - late: 64 trades, −34 pp.

## Follow-up: throttle stake on the book's own recent record (pre-registered 7f01baba)

**All 6 variants fail.** They make the book WORSE in every era, E0 included. (A datetime dtype bug was fixed after
the first run crashed; the rule is unchanged.)

| signal | E0 Δpp (half) | early | late | E0 share throttled |
|---|---|---|---|---|
| last 10 closed trades < 0 | −3.0 | −4.6 | −10.4 | 36% |
| last 20 closed trades < 0 | −3.0 | −1.9 | −6.8 | 42% |
| last 30 d realised < 0 | −10.5 | −0.5 | −6.2 | 68% |

Skipping the trade instead of halving the stake doubles each delta.

**Why it goes wrong:** the trades opened after a losing record are the GOOD ones, in 2022 too. With the d30 signal,
the mean pp per trade in E0 is +0.051 after a losing 30 d and −0.189 otherwise. The book's losses start while its
own record is still positive, at the onset of a selloff. It recovers after a losing run.
