# Quickstart: Degraded-Oracle Sweep (043)

From the repo root unless stated. Run `source ~/.freqtrade_env` first. Run one job at a time, and
never touch the live dry-runs.

```bash
S=user_data/strategies; PY=".venv/bin/python"; M="cd $S && PYTHONPATH=.:evaluation ../../$PY -m"
```

## 1. Unit tests (no freqtrade, no data)
```bash
cd $S && ../../.venv/bin/python -m pytest utils/tests/test_leak_oracle.py research/leak_oracle/tests evaluation/tests/test_run_folds_leak_oracle.py -q
```
Expected: all pass. They cover determinism, flip/magnitude BA in expectation, off mode returning
the same object, refusal outside backtest, and the preflight's two paths.

## 2. Byte identity (SC-001)
```bash
for s in Ichimoku Ichimoku_LO; do .venv/bin/freqtrade backtesting -c $S/config/config_wf.json \
  --strategy-path $S/SimpleStrategies -s $s --timerange 20230101-20260907 \
  --export trades --backtest-filename /tmp/lo_$s.json; done
cd $S && PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.leak_oracle.bytecheck /tmp/lo_Ichimoku*.json
```
Expected: `IDENTICAL n_trades=…` (pair, open_date, close_date, profit_abs all equal).

## 3. Refusal (SC-002)
```bash
.venv/bin/freqtrade trade --dry-run -c $S/config/config_wf.json --strategy-path $S/SimpleStrategies \
  -s Ichimoku_LO_perfect --db-url sqlite:////tmp/lo_refuse.sqlite
```
Expected: exits at startup with `LeakOracleRefused: … run mode dry_run …`. No order is placed. Use a
throwaway db, and do not use the live configs.

## 4. Causality (R8)
`freqtrade lookahead-analysis` on `Ichimoku_LO` reports no bias, and on `Ichimoku_LO_perfect` it reports
bias. Both are recorded in `research/leak_oracle/causality.json`.

## 5. Census → calibration → generate → sweep
```bash
# preregistration.json committed FIRST (tasks T010), then the census backtest of the committed
# Ichimoku_LO_perfect over 2021-03-01..2026-09-07 (tasks), then:
eval "$M research.leak_oracle.calibrate"
eval "$M research.leak_oracle.generate"
eval "$M research.leak_oracle.sweep --arms off,perfect"      # instrument checks first
eval "$M research.leak_oracle.sweep --arms all"              # ~4.5 h, background
```

## 6. Score, predict, decide
```bash
eval "$M research.leak_oracle.cells"
eval "$M research.leak_oracle.predictors"
eval "$M research.leak_oracle.verdict"
eval "$M research.leak_oracle.report"
```
Expected: one verdict (BUILD / DONT_BUILD / INCONCLUSIVE) with the per-era break-even, the
achievable BA and the gap.
