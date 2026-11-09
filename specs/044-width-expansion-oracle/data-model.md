# Data Model: Width-Expansion Oracle

| Entity | Fields | Rules |
|---|---|---|
| **Leaked signal** | name `bb_width_expansion_24`, horizon 24, value `log(bw[t+24]/bw[t]) − log K`, σ = 1 | NaN where t+24 is beyond the data; bit = value > 0 |
| **Pre-registration** | question, R0 disclosure, k procedure, eras, gate rule, grid (043), predictors, verdict rule, minimum candidates (300 per era) | committed before the census arm runs; every result must post-date its commit |
| **k** | value, census sha, n per era, realised perfect pass share per era | k = exp(median r) over all census candidates with finite r; written once, never refit |
| **Arm** | tag, mode, K, seed, level; class; two plans (wf, E0) | tags `census`, `off`, `perfect`, `flip_pXX_sN`, `mag_bXX_sN`, `replay_<pred>` |
| **Window** | id (`y22_f00..f03`, `f00..f14`), test range, era | E0 = y22_*, early = f00–f07, late = f08–f14 |
| **Cell** | arm × era: n_trades, gross, net5, net15, per-trade, max DD (net5), pp, skill (BA, accuracy, pass rate, n candidates), missing windows, model-key hashes | missing windows → verdict refuses |
| **Gate result** | per era off/perfect net5, per-trade, trades; pass per era; overall | pass iff perfect net5 > 0 and > off net5 in every era |
| **Achievable** | predictor × era: BA, 95% day-block CI, n, diff vs persistence + CI; null | only if the gate passed |
| **Verdict** | DONT_BUILD_NO_CEILING / BUILD / DONT_BUILD / INCONCLUSIVE; B, A, persistence BA, gaps | by the committed rule |

State flow: pre-registration committed → census arm → k → off, perfect → gate →
(fail: verdict, report, stop) | (pass: calibrate → ladder → predictors → replay → verdict → report).
