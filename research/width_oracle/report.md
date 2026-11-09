# 044 Width-expansion oracle on the gbb width book — report

Spec: `specs/044-width-expansion-oracle/`. Rule: `preregistration.json` (commit `7b3ab722`), committed before any oracle backtest. **A screen**: NNNC is suspended until the 036 cost gate opens; nothing here is adopted.

## SUMMARY

**Verdict: DONT_BUILD_NO_CEILING.** Perfect knowledge of the bit `bb_width[t+24] / bb_width[t] > k` does not beat the width book after costs in any era, so no forecaster of it can; the noise ladder and the predictors were not run (pre-registered stop).

k = 0.4517 (median over 17879 census candidates). On the width book's candidates band width usually CONTRACTS: the median candidate's width 24 bars later is 45% of its entry width (the book enters at unusually wide bands). So the perfect bit admits the half of candidates whose width holds up best, not literal expansions.

| Era | candidates | off trades | off net5 | off /trade | perfect trades | perfect net5 | perfect /trade | perfect − off | gate |
|---|---|---|---|---|---|---|---|---|---|
| E0 | 6482 | 602 | -1831 | -3.04 | 362 | -2004 | -5.54 | -173 | FAIL |
| early | 5250 | 503 | +4003 | +7.96 | 254 | +2236 | +8.80 | -1767 | FAIL |
| late | 6212 | 478 | +1239 | +2.59 | 306 | +261 | +0.85 | -977 | FAIL |

Net in USDT over the era's windows after the 0.10%/side fee and 5 bp/side slippage. 15 bp/side: E0 off -2514 vs perfect -2434; early off +3454 vs perfect +1955; late off +798 vs perfect -29. pp (sum of per-window wallet %): E0 off -14.9 vs perfect -17.9; early off +42.8 vs perfect +23.8; late off +14.6 vs perfect +4.1.

## Why it fails (descriptive, not pre-registered)

The width book's own trades split by the bit at their entry candle (99.9% matched to a census row):

| Era | width holds (bit 1): n / net5 / per trade | width collapses (bit 0): n / net5 / per trade |
|---|---|---|
| E0 | 313 / -1659 / -5.30 | 289 / -172 / -0.60 |
| early | 226 / +2058 / +9.11 | 275 / +1929 / +7.01 |
| late | 271 / +158 / +0.58 | 207 / +1081 / +5.22 |

- The bit's information does not point one way: the trades whose width collapses are the better ones in 2022 and late, the worse ones in early. No direction of the bit is consistent across eras.
- In early both halves are profitable, so any filter that removes about half the trades has a lower total than the book. The pre-registered rule (net > off) cannot be passed there by a halving confirmation of any quality; perfect's per-trade gain in early (+0.84) is real but does not pay for the trades it drops.
- The perfect arm's trade counts are not half of off's because a blocked entry frees the pair for a later candidate (held-pair rule unchanged).

## Instrument checks

- Liveness overall: **OK**. Off trades == the existing `w_free` records on all 15 folds: True. Census (blocks nothing) trades == off trades in every window; every perfect-admitted candidate had bit 1; perfect ≠ off.
- Model keys: every fold record's key equals the reference record's (`w_free_fNN`, `y22cs_aro_rv_fNN`); the oracle bases resolve their bases' keys (NNNC_W_FREE_WX: True, NNNC_W_FREE_Y22_WX: True, NNNC_W_FREE_Y22: True). Weight files before the study: 1095, after: 1095.
- Refusal: NNNC_W_FREE_WX_census: rc 1 at startup; NNNC_W_FREE_WX_perfect: rc 1 at startup. Finding: `LeakOracleMixin` overrode `bot_start`, which BaseStrategy keys NN weights on, so every oracle arm re-keyed its model; the override was removed (construction and populate_entry_trend still refuse).

## Census

| Era | candidates | pairs | median ratio | perfect pass share |
|---|---|---|---|---|
| all | 17944 | 10 | 0.4517 | 0.5 |
| E0 | 6482 | 9 | 0.4911 | 0.5474 |
| early | 5250 | 10 | 0.3843 | 0.4088 |
| late | 6212 | 10 | 0.4753 | 0.5274 |

## Caveats

- E0 (2022) is DESCRIPTIVE: its model was trained on 2023-01-02..2026-09-07. The model only feeds exit-side columns, identically in every arm, and the plan keeps `y22cs_aro_rv`'s threshold 0.762.
- Costs are rough (fee + 5 bp/side slippage); the 036 cost model is not open yet.
- k is the pooled median, so the pass share varies by era (0.41–0.55); this was pre-registered.
