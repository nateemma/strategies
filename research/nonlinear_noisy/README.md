# 049 non-linear-noisy — state-space filters

Spec `specs/049-non-linear-noisy/` (with `literature.md`). Rule `preregistration.json` (641f7f95). Report `report.md`.

```bash
cd user_data/strategies; P="PYTHONPATH=.:evaluation ../../.venv/bin/python"
for m in params series frontier projection quantities gates verdict report; do $P -m research.nonlinear_noisy.$m; done
# the visualization (venv active, repo root):
zsh user_data/strategies/scripts/plot_strat.sh -c user_data/strategies/config/config_wf.json -n 14 StateFilters SF_FilterPlot SOL/USDT
```

## The library: `utils/StateFilters.py`

The library holds causal rolling filters:
- Kalman local level, local trend and trend + accel, each with optional robust and adaptive variants;
- IMM over trend / chop / turbulent;
- BOCPD;
- Hamilton 2-state variance;
- time-varying beta to BTC;
- a 2-regime stochastic-volatility particle filter.

**API:** every filter is `fn(inputs, bars, …, state=None) -> (outputs, state)`. Running it in chunks with the
carried state gives exactly the single-pass result, and no smoother is ever used. `Rolling(fn, inputs)` processes
only candles newer than its cache, which suits freqtrade's process_only_new_candles and live use.

**Speed:** the full 205k-bar history takes 0.1–2.8 s per filter, and a one-candle update about 0.01 ms.

**Why the old FBB_KalmanSIMD couldn't be rolled:** it ran `rolling().apply()` with simdkalman's `smooth()` on
re-standardised windows.

## Result 2026-11-10: NO_CANDIDATE; none of the notes' three claims holds

**0. No measurement noise.** The 2021 MLE of the local-trend model gives r ≈ 0 and q_vel ≈ 0 on every pair. A
15-minute close is its own best estimate, so the likelihood-optimal Kalman filter is the identity, and
"de-noising" is a smoothing choice like an EMA span.

**1. Whipsaw:** claim 1 fails.
- At the EMA's own lag (spans 6/12/24), the Kalman families have 18–32% MORE false crossings, not fewer.
- IMM is the worst. Adaptive is mixed and doesn't hold in every era. ZLEMA never reaches the EMA's lag range.

**2. Projected crossings:** claim 2 fails.
- The projection beats 047's mechanical forecaster on only 7–10% of rows.
- 047's survivor reaches BA 0.52–0.53 against a 0.666 break-even, and its split loses money.

**3. Present-state quantities (sizer leads):** none pass 047's rule. The nearest:
- the signed innovation z (larger downside surprise at entry is better): raw late passes, E0 fails;
- IMM p_trend / p_turbulent: raw late only.

The 046 dymi burst passes raw (late +7.49, E0 +11.00) but NOT decile-stratified by the trade's own 24-bar return
(+3.90 / +6.90 against p99s of 5.99 / 7.15). Part of its effect is the trade's own outcome, which is a caution for
046.

**4. Bear gates:** claim 3 fails.
- BTC / breadth / own-pair slope gates keep only 18–31% of trades and lose on the kept ones.
- The 2023–26 gain forgone (4.0–4.8k USDT) exceeds the 2022 loss avoided (1.4–2.4k).
- The cause: a reversion book buys after drops, when velocity is negative by construction.
- The volatility and drawdown baselines also fail.

**Reproducibility:** a from-scratch recompute is identical, wall times excepted.

**Keep:** the library (rolling-safe filters for any future use) and the plot tool.
