# 076 option-flow screen: report

**Verdict: NO_SIGNAL** []

- Trades: A 222 (net +1653 USDT), B 328 (net +323).
- Truncation: PASS on 20 cuts. Controls: ctl_fwd True, ctl_random False (needs True / False).

Gains are USDT per trade, kept minus all, per window.

| feature | gate kept A/B | gate gain A/B | p95 A/B | gate PASS | opposite sign gain A/B | split side | split gain A/B | p99 B | split PASS | B25 cut net | ρ dvol_z90 | ρ BTC atr | coverage A/B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pcr | 0.64/0.75 | +0.11/-0.05 | +1.97/+2.19 | no | -0.20/+0.14 | 1 | +0.74/+2.04 | +3.52 | no | +92 | +0.06 | +0.08 | 1.00/1.00 |
| put_buy | 0.88/0.92 | +0.93/+0.37 | +1.14/+1.39 | no | -6.68/-4.43 | 0 | +0.08/+5.93 | +6.80 | no | -86 | -0.17 | -0.15 | 1.00/1.00 |
| skew | 0.72/0.70 | +0.66/-0.16 | +1.66/+2.51 | no | -1.70/+0.38 | 1 | +1.25/+0.88 | +4.18 | no | +132 | -0.10 | +0.18 | 1.00/1.00 |
