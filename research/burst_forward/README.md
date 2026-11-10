# 048 blind forward check of the 046 burst sizer

Spec: `specs/048-burst-sizer-forward/`. Rule: `preregistration.json` (ed1411b3), committed before any forward arm ran.

```bash
cd user_data/strategies; P="PYTHONPATH=.:evaluation ../../.venv/bin/python"
$P -m research.burst_forward.build
zsh -ic 'cd …/user_data/strategies && PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.burst_forward.run'
$P -m research.burst_forward.instrument && $P -m research.burst_forward.analyze && $P -m research.burst_forward.report
```

## Result 2026-11-10: INCONCLUSIVE (pre-registered); the mechanism did not show forward

Window: 2026-09-07..11-10, fold f14 frozen, base 150 / wallet 2500.

**Instrument:** all checks OK.
- neutral == width (48 trades);
- realised multiplier burst 1.53 / calm 0.79;
- independent flag == tag on 100%;
- entries 100%;
- data audit clean.

**Reading:**

| arm | pp | trades |
|---|---|---|
| width | +4.57 | 48 |
| sizer | +4.31 | 48 |
| placebo | +4.79 | 48 |

- sizer − width −0.26 pp: paired −6.60 USDT, 90% CI [−18.0, +5.3];
- placebo − width +0.22 pp;
- 12 burst trades.

**Mechanism (descriptive, width book's trades):**
- burst 140 bp [68, 203] vs calm 166 bp [102, 220];
- difference −26 bp [−117, +63].
- The in-sample gaps were +102 early, +131 late and +177 in 2022, all above this interval's upper bound. The
  window does not show the burst advantage at its in-sample size. With only 12 burst trades, that is a warning,
  not a refutation.

Nothing is adopted. Power was stated before the run (P(positive | real) ≈ 0.79).
