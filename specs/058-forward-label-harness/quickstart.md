# Quickstart / validation: 058 forward-label harness

From `user_data/strategies`, with `. ~/.freqtrade_env` and `export PYTHONPATH=.:evaluation`;
`PY=../../.venv/bin/python`.

1. **Unit tests (no MLX training, no real data)**
   `$PY -m pytest research/flh/tests -q` → all pass: label look-ahead self-tests on synthetic series, windowing /
   purge (no training row's label reaches the test window), cell hashing / resume, tiny synthetic end-to-end cell.

2. **Caches**
   `$PY -m research.flh build-cache --inputs aro24 raw8 raw8_xa --labels multi_horizon_vote triple_barrier_atr ret_sign`
   → per-pair parquet frames; self-test table, every label PASS with its measured reach.

3. **Reproduction gate (US2)** — only when no other heavy job runs
   `$PY -m research.flh repro --target cs_tba`
   → inference parity: production weights through harness inference match stored 057 predictions (max |Δ| ≤ 1e-5
   every fold); retrain parity: per-era own / return AUC within ±0.01 of the 057 cs_tba card; `repro.json` PASS.

4. **One cell (US1)**
   `$PY -m research.flh cell --label multi_horizon_vote --inputs aro24 --window 16 --arch LSTM_RAW --size m --recipe production --folds screen`
   → card at `research/model_check/runs/flh__<hash>__adhoc/`; its tree / linear own-AUCs ≈ the 057 lb_mhv card's
   (.587 / .572, .546 / .542 on the screening subset, within CI); timing ≤ 30 min (SC-001).

5. **Recipe diagnosis (US3)**
   `$PY -m research.flh diagnose --label multi_horizon_vote --inputs aro24 --window 16`
   → diagnostics written first; variants listed with own-AUC vs tree; adopted recipe (or a written reason).

6. **Matrix (US4/5)**
   commit `research/flh/matrices/m1.json` and the promotion rule; `$PY -m research.flh matrix --matrix research/flh/matrices/m1.json`;
   interrupt once and re-run → no cell retrained; then `table` and `promote`.
