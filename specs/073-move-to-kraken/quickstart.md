# 073 Quickstart (validation)

From `user_data/strategies`, `PY="PYTHONPATH=.:evaluation ../../.venv/bin/python -m"`.

1. Data: `$PY research.venue_kraken.convert` -> manifest lists 10 pairs; `$PY research.venue_kraken.forward --check`
   -> overlap agreement >= 99% before forward bars are used.
2. Depth: `zsh scripts/depth_recorder.sh status kraken` -> running, last line `29/29 ok`.
3. Frozen books: `research/venue_kraken/run_books.sh` then `$PY research.venue_kraken.books` -> every book
   `datadir ok`, not `void`.
4. Tier read: `$PY research.venue_kraken.tiers` -> per book x wallet x entry type the tier reached and net %/yr per half.
5. Re-tune (4a): `research/venue_kraken/run_retune.sh` -> one parameter space at a time; selection file committed
   before the late read.
6. Phase B queue: `research/venue_kraken/run_phase_b.sh` (nohup) -> log shows it waiting on the active chains; no
   training starts while any is alive.
