# Quickstart: 090 screen

From `user_data/strategies`, CPU only:

1. `PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m pytest -q research/exit_dec/test_dec.py` — passes.
2. `... -m research.exit_dec.dec labels` — prints per point / period / seed the reproduced bound vs 089's; exit 0.
3. `... -m research.exit_dec.dec features` — truncation changes 0; missing rows listed.
4. `... -m research.exit_dec.dec check` — instrument PASS (no gains read).
5. Commit `research/exit_dec/preregistration.json` on its own.
6. `nohup zsh research/exit_dec/run_dec.sh >> research/exit_dec/out/run_dec.log 2>&1 &` — writes `out/screen.json`
   with PASS / STOP per point and commits.

Expected: three verdicts, each with both halves' points/yr, hold share vs training share, placebo rank, and share of
the 089 ceiling.
