# 055 ZLEMA trend oracle

Question: is a ZLEMA-smoothed forward trend worth predicting instead of the raw forward return?
Pre-registration: `preregistration.json` (commit 0d4c1489). Code: `zo.py`; signals: `utils/TrendOracleSignals.py`.

## Stage 1 (2026-11-15): perfect-knowledge ceiling -> STAGE_2 for both books

Each arm enters only when the true future sign is up: zlema_trend = log(z[t+h]/z[t]), z = ZLEMA_n(close);
raw_trend = log(c[t+h]/c[t]). 15 folds, existing models reused (model keys equal the bases, plans never train).

Instrument (`results/instrument.json`): ok. The mode-off arms reproduce the recorded books on f00 and f08 (trade hashes
match), all model keys match, every perfect cell changes the trades in both eras.

Gate (`results/gate.json`): net5 = profit_abs - stake x 2 x 5 bp, summed per era.

| book | off early / late | ZLEMA cells passing | RAW cells passing |
|---|---|---|---|
| nnp (NNPredict default) | +1,379 / -887 | 9 of 9 | 3 of 3 |
| wfree | +4,003 / +1,239 | 6 of 9 (fail: zl24_h4, zl48_h4, zl48_h16 -- late or early not > off) | 3 of 3 |

ZLEMA minus RAW net5 (early / late): only **nnp zl12_h16 (+403 / +710)** beats the raw target in both eras.
nnp zl12_h48 is -171 / +373; on wfree every cell loses in early (zl12: -1,405 / -1,034 / -875 at h4/16/48),
late is positive for zl12 at all h and zl24_h48. Longer spans lose more everywhere: the smoothed target admits
fewer trades (e.g. nnp zl48_h4 n 287 vs raw_h4 2,374 early). Per trade, ZLEMA cells earn more (nnp 7-13 vs RAW 4-7
net5 per trade); in total they earn less.

Reading: a ceiling exists for both targets, so per the rule both books go to stage 2; but stage 2's verdict needs the
ZLEMA margin over the achievable predictor to beat RAW's, and at the ceiling RAW is already ahead in most cells.
Live candidates for stage 2: zl12 (h16, h48) on nnp; zl12 on wfree late only.
