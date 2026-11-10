# 045 Indicator value-of-information screen on the gbb width book — report

Spec: `specs/045-indicator-voi-screen/`. Rule: `preregistration.json` (commit `d8ac5009`), committed before stage 1 read any P&L. **A screen**: NNNC is suspended until the 036 cost gate opens; no backtest was run and nothing is adopted.

## SUMMARY

**Verdict: CANDIDATES** — base:dymi_period.

- **Whose future is worth knowing**: 235 of 541 scored columns pass stage 1 (expected by chance ≈ 0.054). Almost all of them are the trade's own price move in another form: the median |Spearman| of their 24-bar change with the trade's forward 24-bar return is 0.52. Knowing a moving average or band level 6 h ahead is knowing the return.
- **Whose future can be forecast**: the persistence ranking is led by E0: `base:dymi_period` 0.981, `ni:ni_po_fl` 0.858, `raw8:log_hc` 0.848; early: `base:dymi_period` 0.978, `base:macdhist` 0.919, `MACDsignal:macdhist` 0.919; late: `base:dymi_period` 0.985, `base:macdhist` 0.886, `MACDsignal:macdhist` 0.886 (balanced accuracy on the book's trades).
- **Can a forecast keep the value**: 1 of 235 survivors keep it in every era under some causal forecaster (stage 3).
- Why the lists differ: the valuable futures are directional, and a column's direction 6 h ahead is as hard to forecast as price (038); the forecastable futures are smooth or volatility-like columns, whose change is mostly their current state and carries little about the trade.

## Instrument checks

- (a) cache band-width bit vs 044 census bit: 0.999943 agreement on 17608 candidates (values within 1e-4: 0.997331) — OK.
- (b) 044's descriptive split reproduced exactly from the census bit, and the cache bit gives the same split on the same trades — OK. 13 E0 trades ({'LINK/USDT': 3, 'NEAR/USDT': 8, 'ZEC/USDT': 2}, net5 -264.1) sit on the cache's warm-up bars and are unmatched in every column (amended before registration).
- (c) positive control (forward return): gain late +12.67 vs p99 +4.63, E0 +20.38 vs +6.15 — PASS.
- (d) placebo: gain late +2.20 vs p99 +3.37, E0 -1.43 vs +5.12 — fails as required.

## Stage 1 — value of the future (per trade, USDT net5)

643 value columns: 541 scored, excluded {'degenerate': 92, 'calendar': 6, 'coverage': 4}. Gain = mean net5 of the kept half minus the era's book mean per trade; direction d chosen on early. Book per trade: E0 −3.04, early +7.96, late +2.59.

Top 20 by the pre-registered statistic (lower null rank of late/E0):

| Column | tag | d | early | late (p99) | E0 (p99) | ρ fwd | stratified late / E0 |
|---|---|---|---|---|---|---|---|
| `base:close_safe` | price_level | 1 | +6.77 | +12.69 (+3.89) | +19.66 (+5.82) | +0.88 | +0.41 / +0.16 |
| `TEMACross:tema_short` | price_level | 1 | +5.48 | +12.67 (+4.69) | +17.86 (+6.22) | +0.84 | +9.38 / +8.82 |
| `PSAR:ema200/close` | indicator | 0 | +6.02 | +10.45 (+4.27) | +19.11 (+6.19) | -0.90 | +2.01 / +12.28 |
| `base:ema200/close` | indicator | 0 | +6.02 | +10.45 (+4.27) | +19.11 (+6.19) | -0.90 | +2.01 / +12.28 |
| `Ehlers_LW:lw_cycle_buy` | price_level | 1 | +4.23 | +11.34 (+4.39) | +15.46 (+6.01) | +0.72 | +6.46 / +9.27 |
| `Ehlers_LW:lw_trend_sell` | price_level | 1 | +5.00 | +10.51 (+4.12) | +16.20 (+6.21) | +0.73 | +6.56 / +10.56 |
| `base:vwap_neg` | indicator | 1 | +3.80 | +10.39 (+4.21) | +16.28 (+6.54) | +0.55 | +0.77 / -1.71 |
| `LWBreakout:buy_level` | price_level | 1 | +4.96 | +10.33 (+4.08) | +16.18 (+6.39) | +0.74 | +5.94 / +10.14 |
| `LWBreakout:sell_level` | price_level | 1 | +4.89 | +10.63 (+4.10) | +15.73 (+6.25) | +0.73 | +6.73 / +9.10 |
| `base:ss_close` | price_level | 1 | +4.84 | +10.10 (+4.06) | +16.24 (+6.67) | +0.71 | +5.31 / +11.04 |
| `Ehlers_LW:lw_trend_buy` | price_level | 1 | +4.86 | +10.08 (+4.13) | +16.12 (+6.32) | +0.73 | +5.78 / +10.11 |
| `EMACross:ema_short` | price_level | 1 | +4.69 | +9.20 (+3.82) | +16.54 (+6.68) | +0.72 | +4.75 / +11.32 |
| `LWRevert:buy_level` | price_level | 1 | +4.24 | +10.24 (+4.25) | +15.47 (+5.89) | +0.72 | +5.78 / +9.42 |
| `Ehlers_Ichimoku:cloud_top/close` | indicator | 0 | +4.62 | +9.54 (+3.66) | +16.14 (+5.33) | -0.70 | +2.73 / +10.38 |
| `LWRevert:sell_level` | price_level | 1 | +4.68 | +9.72 (+4.00) | +15.94 (+6.08) | +0.72 | +4.99 / +7.43 |
| `Ehlers_Ichimoku:chikou_bullish` | indicator | 1 | +3.33 | +9.91 (+5.87) | +15.67 (+6.42) | +0.51 | +3.73 / +13.27 |
| `Ehlers_Ichimoku:senkou_span_b/close` | indicator | 0 | +4.26 | +9.60 (+3.97) | +15.89 (+5.83) | -0.71 | +1.58 / +9.69 |
| `Ichimoku:senkou_span_b/close` | indicator | 0 | +4.26 | +9.60 (+3.97) | +15.89 (+5.83) | -0.71 | +1.58 / +9.69 |
| `EWO:ewo` | indicator | 1 | +2.18 | +10.44 (+4.28) | +15.05 (+5.93) | +0.64 | +4.21 / +10.46 |
| `Ehlers_LW:lw_cycle_sell` | price_level | 1 | +5.05 | +9.66 (+4.01) | +15.80 (+6.21) | +0.72 | +4.93 / +7.95 |

Survivors least tied to the trade's own direction (lowest |ρ fwd|; descriptive):

| Column | tag | ρ fwd | gain early / late / E0 | stratified early / late / E0 |
|---|---|---|---|---|
| `base:dymi_period` | indicator | +0.11 | +4.78 / +6.87 / +11.25 | +3.73 / +4.72 / +7.43 |
| `base:adx` | indicator | -0.28 | +1.56 / +4.25 / +11.69 | +0.17 / +1.90 / +8.66 |
| `raw8:ret4` | indicator | +0.28 | +2.54 / +5.38 / +6.67 | +1.24 / +3.01 / +3.39 |
| `base:adx_scaled` | indicator | -0.28 | +1.51 / +4.16 / +12.09 | +0.33 / +1.73 / +8.99 |
| `VZO:vzo` | indicator | +0.30 | +1.50 / +4.10 / +7.26 | -0.45 / +1.64 / +3.90 |
| `EhlersBase:dpo` | price_scaled | +0.31 | +0.67 / +6.04 / +8.88 | -0.60 / +4.14 / +6.55 |
| `Ehlers_BB:dpo` | price_scaled | +0.31 | +0.67 / +6.04 / +8.88 | -0.60 / +4.14 / +6.55 |
| `Ehlers_DC:dpo` | price_scaled | +0.31 | +0.67 / +6.04 / +8.88 | -0.60 / +4.14 / +6.55 |
| `Ehlers_DYMI:dpo` | price_scaled | +0.31 | +0.67 / +6.04 / +8.88 | -0.60 / +4.14 / +6.55 |
| `Ehlers_Fisher:dpo` | price_scaled | +0.31 | +0.67 / +6.04 / +8.88 | -0.60 / +4.14 / +6.55 |
| `Ehlers_Ichimoku:dpo` | price_scaled | +0.31 | +0.67 / +6.04 / +8.88 | -0.60 / +4.14 / +6.55 |
| `Ehlers_Indicator:dpo` | price_scaled | +0.31 | +0.67 / +6.04 / +8.88 | -0.60 / +4.14 / +6.55 |

Survivor groups (|ρ| > 0.95 between their changes): 69 groups; largest sizes [46, 14, 12, 12, 12, 12, 12, 8].

## Stage 2 — forecastability (balanced accuracy on the book's trades)

Most forecastable by persistence (descriptive; mean BA over the three eras):

| Column | tag | P BA E0 / early / late | stage 1 |
|---|---|---|---|
| `base:dymi_period` | indicator | 0.981 / 0.978 / 0.985 | pass |
| `base:macdhist` | price_scaled | 0.828 / 0.919 / 0.886 | fail |
| `MACDsignal:macdhist` | price_scaled | 0.828 / 0.919 / 0.886 | fail |
| `MACDhist:macdhist` | price_scaled | 0.828 / 0.919 / 0.886 | fail |
| `ni:ni_po_fl` | indicator | 0.858 / 0.914 / 0.849 | fail |
| `HTDCP:dsp` | price_scaled | 0.833 / 0.895 / 0.884 | fail |
| `Ehlers_ind_DYMI:dsp` | price_scaled | 0.833 / 0.895 / 0.884 | fail |
| `Ehlers_ROC:dsp` | price_scaled | 0.833 / 0.895 / 0.884 | fail |
| `Ehlers_LW:dsp` | price_scaled | 0.833 / 0.895 / 0.884 | fail |
| `Ehlers_KC:dsp` | price_scaled | 0.833 / 0.895 / 0.884 | fail |
| `Ehlers_Indicator:dsp` | price_scaled | 0.833 / 0.895 / 0.884 | fail |
| `Ehlers_Ichimoku:dsp` | price_scaled | 0.833 / 0.895 / 0.884 | fail |
| `Ehlers_Fisher:dsp` | price_scaled | 0.833 / 0.895 / 0.884 | fail |
| `Ehlers_DYMI:dsp` | price_scaled | 0.833 / 0.895 / 0.884 | fail |
| `Ehlers_DC:dsp` | price_scaled | 0.833 / 0.895 / 0.884 | fail |
| `Ehlers_BB:dsp` | price_scaled | 0.833 / 0.895 / 0.884 | fail |
| `EhlersBase:dsp` | price_scaled | 0.833 / 0.895 / 0.884 | fail |
| `raw8:log_hc` | indicator | 0.848 / 0.876 / 0.848 | fail |
| `EFI:efi` | indicator | 0.810 / 0.874 / 0.864 | fail |
| `base:rvol` | indicator | 0.829 / 0.879 / 0.836 | fail |
| `HTDCP:cg_slope` | indicator | 0.841 / 0.849 / 0.823 | fail |
| `Ehlers_ind_DYMI:cg_slope` | indicator | 0.841 / 0.849 / 0.823 | fail |
| `Ehlers_ROC:cg_slope` | indicator | 0.841 / 0.849 / 0.823 | fail |
| `Ehlers_LW:cg_slope` | indicator | 0.841 / 0.849 / 0.823 | fail |
| `Ehlers_KC:cg_slope` | indicator | 0.841 / 0.849 / 0.823 | fail |

Stage-1 selection: persistence vs challengers (skill = challenger BA − persistence BA):

| Column | P BA E0/early/late | skill I | skill N |
|---|---|---|---|
| `base:dymi_period` | 0.981/0.978/0.985 | +0.000/+0.000/+0.000 | +0.000/+0.000/+0.000 |
| `base:adx` | 0.639/0.667/0.695 | +0.023/+0.054/+0.032 | +0.020/+0.033/-0.013 |
| `raw8:ret4` | 0.773/0.817/0.793 | -0.004/-0.023/+0.013 | +0.011/+0.013/+0.010 |
| `base:adx_scaled` | 0.632/0.652/0.678 | +0.051/+0.053/+0.029 | +0.008/+0.020/-0.013 |
| `VZO:vzo` | 0.793/0.772/0.756 | -0.015/-0.003/-0.015 | -0.019/-0.007/+0.001 |
| `EhlersBase:dpo` | 0.797/0.852/0.850 | +0.087/+0.087/+0.018 | +0.041/+0.071/+0.013 |
| `Ehlers_BB:dpo` | 0.797/0.852/0.850 | +0.087/+0.087/+0.018 | +0.041/+0.071/+0.013 |
| `Ehlers_DC:dpo` | 0.797/0.852/0.850 | +0.087/+0.087/+0.018 | +0.041/+0.071/+0.013 |
| `Ehlers_DYMI:dpo` | 0.797/0.852/0.850 | +0.087/+0.087/+0.018 | +0.041/+0.071/+0.013 |
| `Ehlers_Fisher:dpo` | 0.797/0.852/0.850 | +0.087/+0.087/+0.018 | +0.041/+0.071/+0.013 |
| `Ehlers_Ichimoku:dpo` | 0.797/0.852/0.850 | +0.087/+0.087/+0.018 | +0.041/+0.071/+0.013 |
| `Ehlers_Indicator:dpo` | 0.797/0.852/0.850 | +0.087/+0.087/+0.018 | +0.041/+0.071/+0.013 |
| `Ehlers_KC:dpo` | 0.797/0.852/0.850 | +0.087/+0.087/+0.018 | +0.041/+0.071/+0.013 |
| `Ehlers_LW:dpo` | 0.797/0.852/0.850 | +0.087/+0.087/+0.018 | +0.041/+0.071/+0.013 |
| `Ehlers_ROC:dpo` | 0.797/0.852/0.850 | +0.087/+0.087/+0.018 | +0.041/+0.071/+0.013 |
| `Ehlers_ind_DYMI:dpo` | 0.797/0.852/0.850 | +0.087/+0.087/+0.018 | +0.041/+0.071/+0.013 |
| `HTDCP:dpo` | 0.797/0.852/0.850 | +0.087/+0.087/+0.018 | +0.041/+0.071/+0.013 |
| `ni:ni_ms_rr` | 0.604/0.660/0.638 | +0.015/+0.012/+0.016 | -0.009/+0.001/-0.001 |
| `base:macd_neg` | 0.828/0.841/0.826 | +0.016/+0.037/+0.037 | -0.004/+0.027/+0.028 |
| `base:market_regime` | 0.686/0.687/0.642 | +0.060/+0.076/+0.059 | +0.008/+0.021/-0.028 |
| `STC:stc` | 0.730/0.791/0.740 | +0.010/+0.046/+0.032 | -0.045/+0.048/+0.027 |
| `Aroon:aroonup` | 0.605/0.671/0.644 | -0.004/-0.009/-0.037 | -0.030/-0.003/+0.004 |
| `BBBreakout:bb_lowerband/close` | 0.785/0.834/0.764 | +0.007/+0.019/+0.017 | -0.009/+0.010/+0.031 |
| `BBRevert:bb_lowerband/close` | 0.785/0.834/0.764 | +0.007/+0.019/+0.017 | -0.009/+0.010/+0.031 |
| `EhlersBase:cg` | 0.727/0.764/0.735 | +0.003/-0.018/-0.000 | +0.021/+0.030/+0.025 |
| `Ehlers_BB:cg` | 0.727/0.764/0.735 | +0.003/-0.018/-0.000 | +0.021/+0.030/+0.025 |
| `Ehlers_DC:cg` | 0.727/0.764/0.735 | +0.003/-0.018/-0.000 | +0.021/+0.030/+0.025 |
| `Ehlers_DYMI:cg` | 0.727/0.764/0.735 | +0.003/-0.018/-0.000 | +0.021/+0.030/+0.025 |
| `Ehlers_Fisher:cg` | 0.727/0.764/0.735 | +0.003/-0.018/-0.000 | +0.021/+0.030/+0.025 |
| `Ehlers_Ichimoku:cg` | 0.727/0.764/0.735 | +0.003/-0.018/-0.000 | +0.021/+0.030/+0.025 |

(30 selection columns least tied to direction shown; all are in `results/stage2.json`.)

## Stage 3 — value kept by a causal forecast

Best 15 survivor × forecaster by the worst era's gain:

| Column | forecaster | gain E0 / early / late | p95 E0 / early / late | pass |
|---|---|---|---|---|
| `base:dymi_period` | P | +11.00/+4.77/+7.49 | +6.28/+2.67/+5.04 | True |
| `base:dymi_period` | N | +11.00/+4.77/+7.49 | +6.28/+2.67/+5.04 | True |
| `base:dymi_period` | I | +11.00/+4.77/+7.49 | +6.28/+2.67/+5.04 | True |
| `WOBV:wobv_raw` | P | +2.54/+6.33/+3.15 | +6.68/+3.82/+8.43 | False |
| `base:vwap_neg` | I | +3.65/+1.83/+6.01 | +4.39/+2.25/+3.84 | False |
| `raw8:ret4` | N | +3.87/+1.73/+1.90 | +3.31/+1.29/+2.17 | False |
| `base:close_norm` | I | +4.56/+1.61/+1.83 | +2.96/+1.75/+2.32 | False |
| `base:aroonosc_scaled` | I | +1.68/+1.60/+2.76 | +3.52/+1.74/+2.97 | False |
| `BBRevert:bb_lowerband/close` | N | +5.19/+1.58/+3.06 | +3.69/+2.05/+2.78 | False |
| `BBBreakout:bb_lowerband/close` | N | +5.19/+1.58/+3.06 | +3.69/+2.05/+2.78 | False |
| `raw8:ret4` | I | +3.05/+1.41/+2.17 | +3.05/+1.18/+2.25 | False |
| `raw8:ret4` | P | +3.20/+1.34/+1.95 | +2.86/+1.27/+1.97 | False |
| `ni:ni_ms_rr` | N | +4.57/+1.16/+3.23 | +3.25/+1.61/+2.92 | False |
| `base:di_diff_scaled` | P | +3.50/+1.29/+1.13 | +3.43/+1.20/+1.91 | False |
| `BBRevert:bb_lowerband/close` | I | +4.78/+1.09/+2.39 | +3.20/+1.61/+2.29 | False |

### Candidate `base:dymi_period`

- Persistence BA E0/early/late 0.981/0.978/0.985; challenger skill I +0.000/+0.000/+0.000, N +0.000/+0.000/+0.000; passing forecasters ['I', 'N', 'P'].
- Stage 1 gain E0/early/late at 5 bp +11.25/+4.78/+6.87, at 15 bp +11.11/+4.57/+6.71; kept 127/141/106 of 589/503/478 trades; ρ fwd +0.11.
- The forecast is the column's **present state** (persistence on c[t], c[t]−c[t−24] alone reaches BA ≥ 0.95): the value is in knowing where the column is now, not where it will be. A follow-up is a present-state split or sizer of the book, not a forecaster.

## Caveats

- Offline splits ignore re-sequencing: in a backtest a blocked entry frees its pair for a later candidate (044: perfect-arm counts were not half of off's). A CANDIDATE needs the 043 instrument's backtest.
- E0 (2022) is descriptive for the model: the width book's exits use Y22 weights trained on 2023–26.
- The 037 cache was harvested at SimpleStrategies' Parameter defaults; many columns are copies under other class prefixes (see the survivor groups).
- Multiplicity: two independent p99 confirmations over the scored columns give ≈ 0.054 expected false passes; correlated columns make passes lumpy, not more likely.
- Costs are rough (fee + 5 bp/side); the 036 cost model is not open.
- Stage 2 wall time: 4.8 h.
